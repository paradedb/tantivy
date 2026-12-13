use std::num::NonZeroU64;

use serde::de::Error;
use serde::{Deserialize, Deserializer, Serialize};

/// A count of the documents, exact up to a limit.
///
/// Counting past the limit is of no use to a caller that only shows "1000+ results". The
/// count is collected like a [`crate::aggregation::bucket::FilterAggregation`] that matches
/// every document, so it is reported to [`crate::aggregation::SharedCounts`], and a caller
/// can stop collecting once it has one document more than the limit.
/// See [`RowCountResult`] for the return value.
///
/// # JSON Format
/// ```json
/// {
///     "count": {
///         "up_to": 1000
///     }
/// }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct RowCountAggregation {
    /// The largest count that is reported as exact.
    pub up_to: NonZeroU64,
}

/// Written by hand for the errors: they reach whoever wrote the request.
impl<'de> Deserialize<'de> for RowCountAggregation {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let options = serde_json::Map::deserialize(deserializer)?;
        if let Some(unknown) = options.keys().find(|option| *option != "up_to") {
            return Err(D::Error::custom(format!(
                "`count` does not take {unknown:?}: it counts documents up to `up_to`, and \
                 `value_count` counts the values of a field"
            )));
        }
        let up_to = options.get("up_to").ok_or_else(|| {
            D::Error::custom("`count` needs `up_to`, the largest count to report exactly")
        })?;
        let up_to = up_to.as_u64().and_then(NonZeroU64::new).ok_or_else(|| {
            D::Error::custom(format!(
                "`up_to` must be a whole number of at least 1, not {up_to}"
            ))
        })?;
        Ok(Self { up_to })
    }
}

impl RowCountAggregation {
    /// How many documents have to be counted before the result can only be
    /// [`RowCountRelation::Gte`].
    pub fn documents_needed(&self) -> u64 {
        self.up_to.get().saturating_add(1)
    }

    /// The result for `doc_count` counted documents. A caller that stopped early has
    /// counted more than the limit, and one that did not has counted them all.
    pub fn result(&self, doc_count: u64) -> RowCountResult {
        let up_to = self.up_to.get();
        RowCountResult {
            value: doc_count.min(up_to),
            relation: if doc_count > up_to {
                RowCountRelation::Gte
            } else {
                RowCountRelation::Eq
            },
        }
    }
}

/// The result of a [`RowCountAggregation`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RowCountResult {
    /// The count, or the limit when more documents than the limit match.
    pub value: u64,
    /// Whether `value` is the count or a lower bound of it.
    pub relation: RowCountRelation,
}

/// How a [`RowCountResult`]'s value relates to the number of matching documents.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RowCountRelation {
    /// The value is the number of matching documents.
    Eq,
    /// More documents match than the value.
    Gte,
}
