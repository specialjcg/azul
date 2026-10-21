//! The search behind the AI moves and the analysis.

use std::sync::Mutex;

use azul_engine::Game;
use azul_mcts::{Evaluator, Mcts, SearchConfig, SearchReport};

/// Runs a search over a position, from any thread.
pub trait Searcher: Send + Sync {
    /// Root statistics after `simulations` simulations, determinized from `seed`.
    fn search(&self, game: &Game, simulations: u32, seed: u64) -> SearchReport;
}

/// PUCT search guided by an evaluator, cloned for each search.
#[derive(Debug)]
pub struct PuctSearcher<E> {
    prototype: Mutex<E>,
}

impl<E> PuctSearcher<E> {
    /// Searcher whose evaluators are clones of `evaluator`.
    #[must_use]
    pub const fn new(evaluator: E) -> Self {
        Self {
            prototype: Mutex::new(evaluator),
        }
    }
}

impl<E: Evaluator + Clone + Send> Searcher for PuctSearcher<E> {
    fn search(&self, game: &Game, simulations: u32, seed: u64) -> SearchReport {
        let evaluator = self
            .prototype
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        Mcts::new(SearchConfig::puct(simulations), evaluator, seed).search(game)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use azul_mcts::Playout;

    #[test]
    fn search_runs_the_asked_simulations() {
        let searcher = PuctSearcher::new(Playout::random(1));

        let report = searcher.search(&Game::new(2), 30, 3);

        let visits: u32 = report.moves.iter().map(|stats| stats.visits).sum();
        assert_eq!(visits, 30);
    }
}
