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

/// One searcher for two-player games, another for games of three or four.
pub struct BySeats {
    two: Box<dyn Searcher>,
    table: Box<dyn Searcher>,
}

impl BySeats {
    /// Searcher handing two-player games to `two`, the others to `table`.
    #[must_use]
    pub fn new(two: Box<dyn Searcher>, table: Box<dyn Searcher>) -> Self {
        Self { two, table }
    }
}

impl Searcher for BySeats {
    fn search(&self, game: &Game, simulations: u32, seed: u64) -> SearchReport {
        let searcher = if game.player_count() == 2 {
            &self.two
        } else {
            &self.table
        };
        searcher.search(game, simulations, seed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use azul_mcts::Playout;

    /// Searches nothing, answering as many visits as its id.
    struct Tagged(u32);

    impl Searcher for Tagged {
        fn search(&self, game: &Game, _: u32, seed: u64) -> SearchReport {
            PuctSearcher::new(Playout::random(seed)).search(game, self.0, seed)
        }
    }

    fn visits(report: &SearchReport) -> u32 {
        report.moves.iter().map(|stats| stats.visits).sum()
    }

    #[test]
    fn games_go_to_the_searcher_of_their_player_count() {
        let searcher = BySeats::new(Box::new(Tagged(2)), Box::new(Tagged(7)));

        let counts: Vec<_> = [2, 3, 4]
            .map(|players| {
                let game = Game::with_players(players, 1).expect("two to four players");
                visits(&searcher.search(&game, 30, 1))
            })
            .into();

        assert_eq!(counts, [2, 7, 7]);
    }

    #[test]
    fn search_runs_the_asked_simulations() {
        let searcher = PuctSearcher::new(Playout::random(1));

        let report = searcher.search(&Game::new(2), 30, 3);

        let visits: u32 = report.moves.iter().map(|stats| stats.visits).sum();
        assert_eq!(visits, 30);
    }
}
