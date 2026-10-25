use azul_engine::{Game, Move};
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;

use crate::session::SearchSession;
use crate::{Evaluator, RootNoise};

/// How the search picks the move to follow at each node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Selection {
    /// Try every move once, then upper confidence bound. Ignores priors.
    #[default]
    Uct,
    /// AlphaZero rule: value plus exploration weighted by the move prior.
    Puct,
}

/// What each player of a game of three or more is assumed to play for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Rivalry {
    /// max^n: everyone plays for their own share of the win.
    #[default]
    MaxN,
    /// Paranoid: everyone else plays against the player to move at the root.
    Paranoid,
}

/// Tunable search parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SearchConfig {
    /// Number of simulations per move.
    pub iterations: u32,
    /// Exploration constant of the selection rule.
    pub exploration: f64,
    /// Selection rule.
    pub selection: Selection,
    /// Noise mixed into the root priors, for self-play only.
    pub root_noise: Option<RootNoise>,
    /// Goal of the other players; the same either way with two players.
    pub rivalry: Rivalry,
}

impl SearchConfig {
    /// Exploration constant suited to network priors.
    pub const PUCT_EXPLORATION: f64 = 1.5;

    /// Prior-guided search of `iterations` simulations.
    #[must_use]
    pub const fn puct(iterations: u32) -> Self {
        Self {
            iterations,
            exploration: Self::PUCT_EXPLORATION,
            selection: Selection::Puct,
            root_noise: None,
            rivalry: Rivalry::MaxN,
        }
    }
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            iterations: 1_000,
            exploration: std::f64::consts::SQRT_2,
            selection: Selection::Uct,
            root_noise: None,
            rivalry: Rivalry::MaxN,
        }
    }
}

/// Root statistics of one candidate move.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoveStats {
    /// The candidate move.
    pub candidate: Move,
    /// Simulations that went through it.
    pub visits: u32,
    /// Mean result for the player to move, in `0.0..=1.0`.
    pub mean_value: f64,
    /// Prior the search gave it (uniform without a network).
    pub prior: f32,
}

/// Outcome of one search: statistics of every root move.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SearchReport {
    /// One entry per explored root move.
    pub moves: Vec<MoveStats>,
}

impl SearchReport {
    /// Most visited move, `None` if no move was explored.
    #[must_use]
    pub fn best_move(&self) -> Option<Move> {
        self.moves
            .iter()
            .max_by_key(|stats| stats.visits)
            .map(|stats| stats.candidate)
    }

    /// Result the search expects for the player to move: the mean value of
    /// the root moves weighted by their visits, a draw if none was explored.
    #[must_use]
    pub fn value(&self) -> f64 {
        let visits: u32 = self.moves.iter().map(|stats| stats.visits).sum();
        if visits == 0 {
            return 0.5;
        }
        let weighted: f64 = self
            .moves
            .iter()
            .map(|stats| f64::from(stats.visits) * stats.mean_value)
            .sum();
        weighted / f64::from(visits)
    }
}

/// UCT search with determinized chance (see the crate documentation).
#[derive(Debug, Clone)]
pub struct Mcts<E> {
    config: SearchConfig,
    evaluator: E,
    rng: ChaCha8Rng,
}

impl<E: Evaluator> Mcts<E> {
    /// Search whose determinizations are drawn from `seed`.
    #[must_use]
    pub fn new(config: SearchConfig, evaluator: E, seed: u64) -> Self {
        Self {
            config,
            evaluator,
            rng: ChaCha8Rng::seed_from_u64(seed),
        }
    }

    /// Runs `config.iterations` simulations from `game`.
    pub fn search(&mut self, game: &Game) -> SearchReport {
        let mut session = SearchSession::new(self.config, game.clone(), self.rng.clone());
        while let Some(request) = session.request() {
            let evaluation = self.evaluator.evaluate(request.game, &request.moves);
            session.resolve(&evaluation);
        }
        let report = session.report();
        self.rng = session.into_rng();
        report
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Playout, UniformPolicy};

    const ITERATIONS: u32 = 200;

    /// Neutral values, all prior mass on one move.
    struct FavouriteMove(Move);

    impl Evaluator for FavouriteMove {
        fn evaluate(&mut self, _game: Game, moves: &[Move]) -> crate::Evaluation {
            let priors = moves
                .iter()
                .map(|&candidate| if candidate == self.0 { 1.0 } else { 0.0 })
                .collect();
            crate::Evaluation {
                value: crate::Value::for_first_player(0.5),
                priors,
            }
        }
    }

    fn puct_search(game: &Game, favourite: Move) -> SearchReport {
        let config = SearchConfig {
            iterations: ITERATIONS,
            exploration: 1.5,
            selection: Selection::Puct,
            root_noise: None,
            rivalry: Rivalry::MaxN,
        };
        Mcts::new(config, FavouriteMove(favourite), 6).search(game)
    }

    #[test]
    fn puct_follows_a_strong_prior() {
        let game = Game::new(10);
        let favourite = game.legal_moves()[7];

        assert_eq!(puct_search(&game, favourite).best_move(), Some(favourite));
    }

    #[test]
    fn puct_report_gives_the_root_priors() {
        let game = Game::new(12);
        let favourite = game.legal_moves()[2];

        let report = puct_search(&game, favourite);

        for stats in &report.moves {
            let expected = if stats.candidate == favourite {
                1.0
            } else {
                0.0
            };
            assert!((stats.prior - expected).abs() < f32::EPSILON);
        }
    }

    #[test]
    fn puct_root_visits_add_up_to_iterations() {
        let game = Game::new(11);
        let report = puct_search(&game, game.legal_moves()[3]);

        let visits: u32 = report.moves.iter().map(|stats| stats.visits).sum();
        assert_eq!(visits, ITERATIONS);
    }

    fn mcts(seed: u64) -> Mcts<Playout<UniformPolicy>> {
        let config = SearchConfig {
            iterations: ITERATIONS,
            ..SearchConfig::default()
        };
        Mcts::new(config, Playout::random(seed), seed)
    }

    #[test]
    fn best_move_is_legal() {
        let game = Game::new(5);

        let best = mcts(1).search(&game).best_move();

        assert!(game.legal_moves().contains(&best.expect("a move is found")));
    }

    #[test]
    fn root_visits_add_up_to_iterations() {
        let report = mcts(2).search(&Game::new(6));

        let visits: u32 = report.moves.iter().map(|stats| stats.visits).sum();
        assert_eq!(visits, ITERATIONS);
    }

    #[test]
    fn same_seed_gives_same_report() {
        let game = Game::new(7);

        assert_eq!(mcts(3).search(&game), mcts(3).search(&game));
    }

    #[test]
    fn finished_game_has_no_best_move() {
        let mut game = Game::new(8);
        while let Some(&chosen) = game.legal_moves().first() {
            game.play(chosen).expect("legal move");
        }

        assert_eq!(mcts(4).search(&game).best_move(), None);
    }

    #[test]
    fn best_move_is_the_most_visited() {
        let report = mcts(5).search(&Game::new(9));
        let most_visits = report.moves.iter().map(|stats| stats.visits).max();

        let best = report.best_move().expect("a move is found");

        let best_stats = report.moves.iter().find(|stats| stats.candidate == best);
        assert_eq!(best_stats.map(|stats| stats.visits), most_visits);
    }

    fn stats(visits: u32, mean_value: f64) -> MoveStats {
        MoveStats {
            candidate: Game::new(1).legal_moves()[0],
            visits,
            mean_value,
            prior: 0.0,
        }
    }

    #[test]
    fn value_is_the_visit_weighted_mean() {
        let report = SearchReport {
            moves: vec![stats(3, 1.0), stats(1, 0.0)],
        };

        assert!((report.value() - 0.75).abs() < 1e-12);
    }

    #[test]
    fn unexplored_report_is_a_draw() {
        assert!((SearchReport::default().value() - 0.5).abs() < 1e-12);
    }
}
