mod column_type;
mod format_version;
mod merge;
mod reader;
mod writer;

pub(crate) use column_type::resolve_auto_codec;
pub use column_type::{ColumnType, ColumnTypeAndCodec, HasAssociatedColumnType, StrColumnCodec};
#[cfg(feature = "plain_codec")]
pub(crate) use format_version::PLAIN_CODEC_VERSION;
pub use format_version::{CURRENT_VERSION, Version};
#[cfg(test)]
pub(crate) use merge::ColumnTypeCategory;
pub use merge::{
    DEFAULT_MAX_CODEC_CONVERSION_BYTES, MergeRowOrder, ShuffleMergeOrder, StackMergeOrder,
    compute_merged_term_ord_mapping, merge_columnar, merge_columnar_with_codecs,
};
pub use reader::ColumnarReader;
pub use writer::ColumnarWriter;
