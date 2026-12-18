//! Persisted one-bit vector rows and their scalar sidecars. Reads expose and
//! validate representations without query preparation or scoring policy.

use std::io::{self, Write};
use std::ops::Range;

use common::{BinarySerializable, HasLen, OwnedBytes};
use quant::cascade::QueryRotationPlan;
use quant::sign::encode_unbiased;

use crate::directory::FileSlice;

/// The format fixes zero centering, a seeded orthogonal rotation, and the
/// asymmetric sign estimator. Raw vectors are kept separately for exact reads.
pub(crate) struct SignVectors {
    dim: usize,
    rows: usize,
    storage: SignStorage,
}

enum SignStorage {
    Owned {
        codes: Vec<u8>,
        /// ||x||² / <Rx, sign(Rx)>. Unlike reconstruction's mean-absolute
        /// scale, this corrects the systematic shrinkage of estimated dot products.
        coefficients: Vec<f32>,
        norms_squared: Vec<f32>,
    },
    /// Each column is addressed without reading its contents at open.
    File {
        codes: FileSlice,
        coefficients: FileSlice,
        norms_squared: FileSlice,
    },
}

pub(crate) fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

impl SignVectors {
    pub(crate) fn encode(values: &[f32], dim: usize, plan: &QueryRotationPlan) -> io::Result<Self> {
        if dim == 0 || values.len() % dim != 0 {
            return Err(invalid("invalid sign-vector matrix shape"));
        }
        let rows = values.len() / dim;
        let words = dim.div_ceil(64);
        let mut codes = vec![
            0;
            rows.checked_mul(words)
                .ok_or_else(|| invalid("sign code size overflow"))?
        ];
        let mut coefficients = Vec::with_capacity(rows);
        let mut norms_squared = Vec::with_capacity(rows);
        let mut rotated = vec![0.0; dim];
        let mut scratch = vec![0.0; dim];
        for (row, values) in values.chunks_exact(dim).enumerate() {
            if values.iter().any(|x| !x.is_finite()) {
                return Err(invalid("sign-vector inputs must be finite"));
            }
            let norm_squared = values.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
            rotated.copy_from_slice(values);
            plan.rotate_layer_in_place(0, &mut rotated, &mut scratch);
            let coefficient = encode_unbiased(
                &rotated,
                norm_squared,
                &mut codes[row * words..(row + 1) * words],
            );
            let norm_squared = norm_squared as f32;
            if !coefficient.is_finite() || !norm_squared.is_finite() {
                return Err(invalid("sign-vector norm exceeds the estimator's range"));
            }
            coefficients.push(coefficient);
            norms_squared.push(norm_squared);
        }
        Ok(Self {
            dim,
            rows,
            storage: SignStorage::Owned {
                codes: codes.into_iter().flat_map(u64::to_le_bytes).collect(),
                coefficients,
                norms_squared,
            },
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.rows
    }

    /// Pins only the selected code and sidecar ranges. Validation is deferred
    /// until those rows are read; no query or search policy is needed here.
    pub(crate) fn read(&self, rows: Range<usize>) -> io::Result<SignBatch<'_>> {
        assert!(rows.start <= rows.end && rows.end <= self.rows);
        if rows.is_empty() {
            return Ok(SignBatch::Borrowed {
                codes: &[],
                coefficients: &[],
                norms: &[],
            });
        }
        let words = self.dim.div_ceil(64);
        let batch = match &self.storage {
            SignStorage::Owned {
                codes,
                coefficients,
                norms_squared,
            } => SignBatch::Borrowed {
                codes: &codes[rows.start * words * 8..rows.end * words * 8],
                coefficients: &coefficients[rows.clone()],
                norms: &norms_squared[rows.clone()],
            },
            SignStorage::File {
                codes,
                coefficients,
                norms_squared,
            } => {
                let code_range = rows.start * words * 8..rows.end * words * 8;
                let sidecar_range = rows.start * 4..rows.end * 4;
                let held = (
                    codes.as_slice(),
                    coefficients.as_slice(),
                    norms_squared.as_slice(),
                );
                match held {
                    (Some(codes), Some(coefficients), Some(norms)) => SignBatch::Held {
                        codes: &codes[code_range],
                        coefficients: &coefficients[sidecar_range.clone()],
                        norms: &norms[sidecar_range],
                    },
                    _ => SignBatch::Pinned {
                        codes: codes.slice(code_range).read_bytes()?,
                        coefficients: coefficients.slice(sidecar_range.clone()).read_bytes()?,
                        norms: norms_squared.slice(sidecar_range).read_bytes()?,
                    },
                }
            }
        };
        if self.dim % 64 != 0
            && batch.codes().chunks_exact(words * 8).any(|code| {
                !crate::vector::quantization::quantized_code_tail_is_zero(code, self.dim, 1)
            })
        {
            return Err(invalid("nonzero sign-code tail padding"));
        }
        Ok(batch)
    }

    /// Columnar, fixed-stride representation. The containing format supplies
    /// dimension and rotation; all representations share canonical row numbers.
    pub(crate) fn serialize(&self, out: &mut (impl Write + ?Sized)) -> io::Result<()> {
        u32::try_from(self.len())
            .map_err(|_| invalid("too many sign rows"))?
            .serialize(out)?;
        match &self.storage {
            SignStorage::Owned {
                codes,
                coefficients,
                norms_squared,
            } => {
                out.write_all(codes)?;
                for coefficient in coefficients {
                    coefficient.serialize(out)?;
                }
                for norm in norms_squared {
                    norm.serialize(out)?;
                }
            }
            SignStorage::File {
                codes,
                coefficients,
                norms_squared,
            } => {
                for column in [codes, coefficients, norms_squared] {
                    out.write_all(&column.read_bytes()?)?;
                }
            }
        }
        Ok(())
    }

    /// Reads only the row count and validates framing. Code and sidecar validity
    /// is checked when a scoring batch reads those rows, never at open.
    pub(crate) fn open(input: &mut FileSlice, dim: usize) -> io::Result<Self> {
        if dim == 0 || input.len() < 4 {
            return Err(invalid("missing sign-vector header or dimension"));
        }
        let header = input.slice_to(4).read_bytes()?;
        let rows = u32::deserialize(&mut header.as_slice())? as usize;
        let code_bytes = rows
            .checked_mul(dim.div_ceil(64))
            .and_then(|n| n.checked_mul(8))
            .ok_or_else(|| invalid("sign code size overflow"))?;
        let sidecar_bytes = rows
            .checked_mul(4)
            .ok_or_else(|| invalid("sign sidecar size overflow"))?;
        let total = sidecar_bytes
            .checked_mul(2)
            .and_then(|n| n.checked_add(code_bytes))
            .ok_or_else(|| invalid("sign-vector size overflow"))?;
        let data = input.slice_from(4);
        if data.len() < total {
            return Err(invalid("truncated sign-vector columns"));
        }
        let storage = SignStorage::File {
            codes: data.slice_to(code_bytes),
            coefficients: data.slice(code_bytes..code_bytes + sidecar_bytes),
            norms_squared: data.slice(code_bytes + sidecar_bytes..total),
        };
        *input = data.slice_from(total);
        Ok(Self { dim, rows, storage })
    }
}

/// A representation batch: owned rows or a file's bytes held in memory, both borrowed, or the
/// selected bytes of a file, pinned. Pinning counts a reference on the file's bytes, which
/// threads that score one file would contend on.
pub(crate) enum SignBatch<'a> {
    Borrowed {
        codes: &'a [u8],
        coefficients: &'a [f32],
        norms: &'a [f32],
    },
    Held {
        codes: &'a [u8],
        coefficients: &'a [u8],
        norms: &'a [u8],
    },
    Pinned {
        codes: OwnedBytes,
        coefficients: OwnedBytes,
        norms: OwnedBytes,
    },
}

impl SignBatch<'_> {
    pub(crate) fn codes(&self) -> &[u8] {
        match self {
            Self::Borrowed { codes, .. } | Self::Held { codes, .. } => codes,
            Self::Pinned { codes, .. } => codes,
        }
    }
    /// Turns `estimates`, the unscaled dot product of each row, into
    /// `score(dot product, squared norm)`, decoding and validating the sidecars in the same
    /// pass, so scoring need not traverse these columns a second time. The estimates are
    /// unspecified after an error.
    #[inline]
    pub(crate) fn score(
        &self,
        estimates: &mut [f32],
        score: impl Fn(f32, f32) -> f32,
    ) -> io::Result<()> {
        match self {
            Self::Borrowed {
                coefficients,
                norms,
                ..
            } => score_rows(estimates, coefficients, norms, |&value| value, score),
            Self::Held {
                coefficients,
                norms,
                ..
            } => score_stored_rows(estimates, coefficients, norms, score),
            Self::Pinned {
                coefficients,
                norms,
                ..
            } => score_stored_rows(estimates, coefficients, norms, score),
        }
    }
}

/// [`score_rows`] of little-endian `f32` columns.
#[inline]
fn score_stored_rows(
    estimates: &mut [f32],
    coefficients: &[u8],
    norms: &[u8],
    score: impl Fn(f32, f32) -> f32,
) -> io::Result<()> {
    let (coefficients, _) = coefficients.as_chunks::<4>();
    let (norms, _) = norms.as_chunks::<4>();
    let decode = |bytes: &[u8; 4]| f32::from_le_bytes(*bytes);
    score_rows(estimates, coefficients, norms, decode, score)
}

/// The loop of [`SignBatch::score`]. Whether every row is valid is gathered without a branch, which
/// lets the rows go through vector lanes.
// `&` keeps both comparisons of a range, where `Range::contains` short-circuits on the first.
#[allow(clippy::manual_range_contains)]
#[inline]
fn score_rows<V>(
    estimates: &mut [f32],
    coefficients: &[V],
    norms: &[V],
    decode: impl Fn(&V) -> f32,
    score: impl Fn(f32, f32) -> f32,
) -> io::Result<()> {
    assert!(coefficients.len() == estimates.len() && norms.len() == estimates.len());
    let mut valid = true;
    for ((estimate, coefficient), norm) in estimates.iter_mut().zip(coefficients).zip(norms) {
        let (coefficient, norm) = (decode(coefficient), decode(norm));
        // A comparison with NaN is false, so each range also rules it out.
        valid &= (coefficient >= 0.0) & (coefficient < f32::INFINITY);
        valid &= (norm >= 0.0) & (norm < f32::INFINITY);
        valid &= (coefficient == 0.0) == (norm == 0.0);
        *estimate = score(*estimate * coefficient, norm);
    }
    match valid {
        true => Ok(()),
        false => Err(invalid("invalid sign-vector sidecars")),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use quant::cascade::{LayerKind, LayerSpec, Rotation};

    use super::*;
    use crate::directory::FileHandle;

    fn rotation_plan(dim: usize, seed: u64) -> QueryRotationPlan {
        QueryRotationPlan::new(
            dim,
            &[LayerSpec {
                kind: LayerKind::Sign,
                bits: 1,
                rotation: Rotation::SeededFhtChaCha8 { seed },
            }],
        )
    }

    /// Each row's correction and squared norm.
    fn sidecars(batch: &SignBatch, rows: usize) -> io::Result<Vec<(f32, f32)>> {
        let (mut coefficients, mut norms) = (vec![1.0; rows], vec![1.0; rows]);
        batch.score(&mut coefficients, |dot, _| dot)?;
        batch.score(&mut norms, |_, norm| norm)?;
        Ok(coefficients.into_iter().zip(norms).collect())
    }

    /// A file whose bytes are not held in memory: every read returns a copy.
    #[derive(Debug)]
    struct Unheld(Vec<u8>);

    impl HasLen for Unheld {
        fn len(&self) -> usize {
            self.0.len()
        }
    }

    impl FileHandle for Unheld {
        fn read_bytes(&self, range: Range<usize>) -> io::Result<OwnedBytes> {
            Ok(OwnedBytes::new(self.0[range].to_vec()))
        }
    }

    /// Rows read from a file answer as the same rows borrowed from memory do.
    #[test]
    fn pinned_rows_match_held_rows() -> io::Result<()> {
        let dim = 65;
        let values: Vec<_> = (0..dim * 5).map(|i| (i as f32 * 0.37).sin()).collect();
        let mut bytes = Vec::new();
        SignVectors::encode(&values, dim, &rotation_plan(dim, 7))?.serialize(&mut bytes)?;
        let held = SignVectors::open(&mut FileSlice::from(bytes.clone()), dim)?;
        let unheld = FileSlice::new(Arc::new(Unheld(bytes)));
        let pinned = SignVectors::open(&mut unheld.clone(), dim)?;
        for rows in [0..5, 1..4, 4..5, 2..2] {
            let (held, pinned) = (held.read(rows.clone())?, pinned.read(rows.clone())?);
            if !rows.is_empty() {
                assert!(matches!(held, SignBatch::Held { .. }));
                assert!(matches!(pinned, SignBatch::Pinned { .. }));
            }
            assert_eq!(held.codes(), pinned.codes());
            let count = rows.len();
            assert_eq!(sidecars(&held, count)?, sidecars(&pinned, count)?);
        }
        Ok(())
    }

    #[test]
    fn sign_columns_roundtrip_and_validate_framing_and_tail_bits() -> io::Result<()> {
        let dim = 65;
        let rotation = rotation_plan(dim, 7);
        let values: Vec<_> = (0..dim * 3).map(|i| (i as f32 * 0.37).sin()).collect();
        let vectors = SignVectors::encode(&values, dim, &rotation)?;
        let mut bytes = Vec::new();
        vectors.serialize(&mut bytes)?;
        let opened = SignVectors::open(&mut FileSlice::from(bytes.clone()), dim)?;
        let before = vectors.read(0..3)?;
        let after = opened.read(0..3)?;
        assert_eq!(before.codes(), after.codes());
        assert_eq!(sidecars(&before, 3)?, sidecars(&after, 3)?);
        for end in 0..bytes.len() {
            assert!(SignVectors::open(&mut FileSlice::from(bytes[..end].to_vec()), dim).is_err());
        }
        let mut bad_tail = bytes.clone();
        bad_tail[4 + 8 + 7] |= 0x80;
        let corrupt = SignVectors::open(&mut FileSlice::from(bad_tail), dim)?;
        corrupt.read(1..3)?;
        assert!(corrupt.read(0..1).is_err());
        let scales_start = 4 + 3 * dim.div_ceil(64) * 8;
        let norms_start = scales_start + 3 * 4;
        // Zero is valid only for both values of a row.
        for invalid in [f32::NAN, f32::INFINITY, -1.0, 0.0] {
            for start in [scales_start, norms_start] {
                let mut bytes = bytes.clone();
                bytes[start..start + 4].copy_from_slice(&invalid.to_le_bytes());
                let corrupt = SignVectors::open(&mut FileSlice::from(bytes), dim)?;
                sidecars(&corrupt.read(1..3)?, 2)?;
                assert!(sidecars(&corrupt.read(0..1)?, 1).is_err(), "{invalid}");
                assert!(sidecars(&corrupt.read(0..3)?, 3).is_err(), "{invalid}");
            }
        }
        Ok(())
    }

    #[test]
    fn zero_vector_storage_preserves_zero_codes_and_sidecars() -> io::Result<()> {
        let vectors = SignVectors::encode(&vec![0.0; 128], 64, &rotation_plan(64, 17))?;
        let batch = vectors.read(0..2)?;
        assert!(batch.codes().iter().all(|&b| b == 0));
        assert_eq!(sidecars(&batch, 2)?, [(0.0, 0.0); 2]);
        Ok(())
    }
}
