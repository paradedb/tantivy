use std::cell::Cell;

thread_local! {
    static ACTIVE: Cell<Option<Bm25Pruning>> = const { Cell::new(None) };
}

/// Scoring strategies selected across the segments of a top-k search.
/// A selected strategy need not have skipped any blocks.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[repr(C)]
pub struct Bm25Pruning {
    /// Block-MaxScore for a term disjunction.
    pub block_maxscore: bool,
    /// Block-WAND, including single-term and intersection scorers.
    pub block_wand: bool,
    /// Score threshold checks without block skipping.
    pub basic: bool,
}

impl Bm25Pruning {
    /// Observe the strategies selected by `search` on this thread. Nested
    /// measurements are independent. Merge workers' results with [Self::merge].
    pub fn measure<R>(search: impl FnOnce() -> R) -> (R, Self) {
        struct Restore(Option<Bm25Pruning>);

        impl Drop for Restore {
            fn drop(&mut self) {
                ACTIVE.set(self.0);
            }
        }

        let _restore = Restore(ACTIVE.replace(Some(Self::default())));
        let result = search();
        (result, ACTIVE.get().unwrap())
    }

    /// Include the strategies observed in another search or worker.
    pub fn merge(&mut self, other: Self) {
        self.block_maxscore |= other.block_maxscore;
        self.block_wand |= other.block_wand;
        self.basic |= other.basic;
    }

    pub(crate) fn record(mark: impl FnOnce(&mut Self)) {
        if let Some(mut active) = ACTIVE.get() {
            mark(&mut active);
            ACTIVE.set(Some(active));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Bm25Pruning;
    use crate::query::phrase_query::tests::create_index;
    use crate::query::{AllQuery, DisjunctionPruning, EnableScoring, Query, QueryParser};
    use crate::Score;

    #[test]
    fn observes_selected_scorers_in_independent_scopes() -> crate::Result<()> {
        let index = create_index(&["parent enfant"])?;
        let searcher = index.reader()?.searcher();
        let field = index.schema().get_field("text")?;
        let query = QueryParser::for_index(&index, vec![field]).parse_query("parent OR enfant")?;
        let run = |query: &dyn Query, mode| {
            let scoring =
                EnableScoring::enabled_from_searcher(&searcher).with_disjunction_pruning(mode);
            query.weight(scoring)?.for_each_pruning(
                Score::MIN,
                searcher.segment_reader(0),
                &mut |_, _| Score::MIN,
            )
        };
        let (result, mut outer) = Bm25Pruning::measure(|| {
            run(&*query, DisjunctionPruning::BlockMaxScore)?;
            let (result, inner) = Bm25Pruning::measure(|| run(&*query, DisjunctionPruning::Auto));
            result?;
            run(&AllQuery, DisjunctionPruning::BlockMaxScore)?;
            crate::Result::Ok(inner)
        });
        let inner = result?;
        assert!(inner.block_wand && !inner.block_maxscore && !inner.basic);
        assert!(outer.block_maxscore && !outer.block_wand && outer.basic);
        outer.merge(inner);
        assert!(outer.block_maxscore && outer.block_wand && outer.basic);
        assert_eq!(Bm25Pruning::measure(|| ()).1, Bm25Pruning::default());
        Ok(())
    }
}
