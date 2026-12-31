# Plain column layout

`str` and `bytes` columns have one of two codecs. The configuration sets the codec. With the
`auto` codec, the codec of each column is picked from its values, when the column is written and
again at every merge. The column key tells which codec a column uses.

- **Dictionary** (default): a sorted term dictionary (sstable) and a column of term ordinals.
- **Plain**: the values themselves, without term ordinals. Better suited to columns with a
  high cardinality.

This file describes the plain codec.

## Column key and columnar version

The last byte of the column key is `column_type` for dictionary encoded and non-text columns,
and `0x10 | column_type` for plain-encoded columns (`0x13` for bytes, `0x14` for str).
Column keys must be inserted in sorted order, so a plain column is serialized after the other
columns with the same name.

The columnar footer uses version `4` for files with plain columns and version `3` otherwise.

The plain column footer uses version `2` if any block has kind `FIXED_BLOCK`, and `1` otherwise.
Older readers can reject unsupported columns as soon as they open them.

## Plain column payload

All integers are little endian.

```
PLAIN_COLUMN :=
    [BLOCK]*                                # read lazily, one block at a time
    [BLOCK_INDEX]
    [COLUMN_INDEX]                          # same format as for the other columns
    [BLOCK_INDEX_NUM_BYTES: u32]
    [COLUMN_INDEX_NUM_BYTES: u32]
    [PLAIN_FORMAT_VERSION: u8]

BLOCK_INDEX :=
    [NUM_BLOCKS: u32]
    [VALUE_STARTS: u32 * (NUM_BLOCKS + 1)]  # first value idx of each block, then num values
    [BYTE_STARTS: u64 * (NUM_BLOCKS + 1)]   # start of each block, then the blocks length
```

A block holds at most 100,000 values, and at most 10 MiB of raw bytes, unless it holds a single
larger value. Each block is self-contained: reading a value only requires reading its block.

```
ONPAIR16_BLOCK :=
    [KIND: u8 = 1]
    [NUM_TOKENS - 1: u16]
    [DICT_BYTES_LEN: u32]
    [CODE_OFFSETS_LEN: u32]
    [NUM_CODES: u32]
    [TOKEN_LENS: 4 bits * NUM_TOKENS]       # token length - 1, token 2k in the low nibble
    [DICT_BYTES]                            # tokens concatenated, with the onpair read padding
    [CODE_OFFSETS]                          # BlockwiseLinear (no codec tag), NUM_VALUES + 1 entries
    [CODES: ceil(NUM_CODES * CODE_BITS / 8) + 7]  # CODE_BITS bits per code, then 7 zero bytes

CODE_BITS := ceil(log2(NUM_TOKENS))         # not stored: the minimal width of a token id

RAW_BLOCK :=
    [KIND: u8 = 0]
    [OFFSETS_LEN: u32]
    [OFFSETS]                               # BlockwiseLinear (no codec tag), NUM_VALUES + 1 entries
    [VALUE_BYTES]

FIXED_BLOCK :=
    [KIND: u8 = 2]
    [VALUE_NUM_BYTES: u32]                  # at least 1
    [VALUE_BYTES]                           # NUM_VALUES * VALUE_NUM_BYTES bytes
```

The writer uses `FIXED_BLOCK` for two or more values of the same nonzero width.
It uses `RAW_BLOCK` for other values.

The writer also tries `OnPair16` if the values total at least 4 KiB.

- For `FIXED_BLOCK`, `OnPair16` must use at most half the fixed block size.
- For `RAW_BLOCK`, `OnPair16` must use at most the raw block size.

## Reading a value

The column index maps the document to a value index. A binary search in `VALUE_STARTS` finds
the block. The slot in that block is `value_idx - VALUE_STARTS[block]`.

- For `FIXED_BLOCK`, the reader needs only the five-byte header to locate a value.
  Its offset in `VALUE_BYTES` is `slot * VALUE_NUM_BYTES`.
- For `RAW_BLOCK`, the reader uses `OFFSETS[slot]` and `OFFSETS[slot + 1]` as the bounds in `VALUE_BYTES`.
- For `ONPAIR16_BLOCK`, the reader decodes `CODES[CODE_OFFSETS[slot] .. CODE_OFFSETS[slot + 1]]`
  with the block dictionary.
