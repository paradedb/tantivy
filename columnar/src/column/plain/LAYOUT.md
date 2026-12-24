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

The columnar footer has version 3 if, and only if, it contains at least one plain column.
Columnars without plain columns keep version 2, and older readers can still open them.

The plain column footer has `PLAIN_FORMAT_VERSION` 2 if, and only if, the column has at least
one `FIXED_BLOCK`. Other plain columns keep version 1. A reader that does not know fixed blocks
then fails when it opens the column, not when it reads a fixed block.

## Plain column payload

All integers are little endian.

```
PLAIN_COLUMN :=
    [BLOCK]*                                # read lazily, one block at a time
    [BLOCK_INDEX]
    [COLUMN_INDEX]                          # same format as for the other columns
    [BLOCK_INDEX_NUM_BYTES: u32]
    [COLUMN_INDEX_NUM_BYTES: u32]
    [PLAIN_FORMAT_VERSION: u8]              # 2 if a block is a FIXED_BLOCK, else 1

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

RAW_BLOCK :=                                # for small or incompressible blocks
    [KIND: u8 = 0]
    [OFFSETS_LEN: u32]
    [OFFSETS]                               # BlockwiseLinear (no codec tag), NUM_VALUES + 1 entries
    [VALUE_BYTES]

FIXED_BLOCK :=                              # for values that all have the same length
    [KIND: u8 = 2]
    [VALUE_NUM_BYTES: u32]                  # at least 1
    [VALUE_BYTES]                           # NUM_VALUES * VALUE_NUM_BYTES bytes
```

A block of at least 2 values, all of the same non-zero length, is a `FIXED_BLOCK`, unless
`ONPAIR16` makes it at least 2 times smaller. `ONPAIR16` is tried only on a block of at least
4 KiB of value bytes. A reader can read one value of a fixed block without the rest of the block,
once it has read the first 5 bytes of the block.

Reading a value:
- doc -> value idx: the column index.
- value idx -> block: binary search in `VALUE_STARTS`.
- value idx -> codes: `CODES[CODE_OFFSETS[slot] .. CODE_OFFSETS[slot + 1]]`, with
  `slot = value idx - VALUE_STARTS[block]`.
- codes -> bytes: OnPair decoding with the dictionary of the block.
- slot -> bytes, in a `FIXED_BLOCK`: `VALUE_BYTES[slot * VALUE_NUM_BYTES ..][.. VALUE_NUM_BYTES]`.
