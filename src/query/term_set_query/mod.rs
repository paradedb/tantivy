mod term_predicate;
mod term_set_bitset;
mod term_set_gallop;
#[cfg(feature = "plain_codec")]
mod term_set_plain;
mod term_set_query;
mod term_set_strategy;
mod term_set_weight;

pub use common::TinySet;

pub use self::term_predicate::{ExactFastField, ExactPostings, TermPredicate, TermPredicateQuery};
#[cfg(feature = "plain_codec")]
pub(crate) use self::term_set_plain::{
    plain_scan_cost, scan_costs_less_than_postings, PlainColumnDocSet,
};
pub use self::term_set_query::{FastFieldTermSetQuery, InvertedIndexTermSetQuery, TermSetQuery};
pub use self::term_set_strategy::{StrategyTag, TermSetStrategyConfig};
pub use self::term_set_weight::TermSetWeight;
