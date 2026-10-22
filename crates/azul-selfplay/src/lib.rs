//! Self-play: the search plays both sides and every position becomes a
//! training sample (search visit shares as policy, the final result mixed
//! with the search's own estimate as value).

use std::ops::Range;

use azul_encoding::{MOVE_SLOTS, Position, Sample, encode, final_margin, slot_of};
use azul_engine::{Game, Move, PlayerId};
use azul_mcts::{
    Evaluation, Evaluator, GreedyPolicy, Horizon, LeafRequest, Playout, SearchConfig, SearchReport,
    SearchSession, Value,
};
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::{Rng, SeedableRng};

/// Self-play settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SelfPlayConfig {
    /// Simulations per move.
    pub iterations: u32,
    /// Opening moves drawn in proportion to visits, for variety; later moves
    /// take the most visited one.
    pub sampled_moves: u32,
}

/// Plays one game against itself and returns one sample per move.
#[must_use]
pub fn play_game(config: SelfPlayConfig, seed: u64) -> Vec<Sample> {
    let policy = GreedyPolicy::new(seed, GreedyPolicy::DEFAULT_EXPLORATION_RATE);
    let mut evaluator = Playout::new(policy, Horizon::Rounds(1));
    let search = SearchConfig {
        iterations: config.iterations,
        ..SearchConfig::default()
    };
    let mut game = SelfPlayGame::new(search, config.sampled_moves, seed);
    while let Some(request) = game.request() {
        let evaluation = evaluator.evaluate(request.game, &request.moves);
        game.resolve(&evaluation);
    }
    game.into_samples()
}

/// Settings of [`play_concurrently`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConcurrentConfig {
    /// Search run before every move.
    pub search: SearchConfig,
    /// Opening moves drawn in proportion to visits.
    pub sampled_moves: u32,
    /// Games in progress at once, hence the largest batch of leaves.
    pub concurrency: usize,
}

/// Plays the games of `seeds`, `config.concurrency` at a time. The pending
/// leaves of all running games go to `evaluate_batch` together, which must
/// answer them in order; `on_finished` receives each game as it ends.
pub fn play_concurrently(
    config: ConcurrentConfig,
    mut seeds: Range<u64>,
    mut evaluate_batch: impl FnMut(&[LeafRequest]) -> Vec<Evaluation>,
    mut on_finished: impl FnMut(u64, Vec<Sample>),
) {
    let start = |seed| {
        (
            seed,
            SelfPlayGame::new(config.search, config.sampled_moves, seed),
        )
    };
    let mut running: Vec<(u64, SelfPlayGame)> =
        seeds.by_ref().take(config.concurrency).map(start).collect();
    let mut requests = Vec::with_capacity(config.concurrency);
    loop {
        requests.clear();
        let mut index = 0;
        while index < running.len() {
            if let Some(request) = running[index].1.request() {
                requests.push(request);
                index += 1;
                continue;
            }
            let (seed, finished) = running.swap_remove(index);
            on_finished(seed, finished.into_samples());
            running.extend(seeds.next().map(start));
        }
        if running.is_empty() {
            return;
        }
        let evaluations = evaluate_batch(&requests);
        for ((_, game), evaluation) in running.iter_mut().zip(&evaluations) {
            game.resolve(evaluation);
        }
    }
}

/// A position as recorded before its move: encoding, visit shares, mover.
/// Position, visit shares, mover, and the search's value for the mover.
type Visited = (Position, [f32; MOVE_SLOTS], PlayerId, f32);

/// One self-play game driven leaf by leaf, so that the leaves of many games
/// can be evaluated together.
#[derive(Debug, Clone)]
pub struct SelfPlayGame {
    search: SearchConfig,
    sampled_moves: u32,
    game: Game,
    chooser: ChaCha8Rng,
    /// Search of the current position, `None` once the game is over.
    session: Option<SearchSession>,
    visited: Vec<Visited>,
}

impl SelfPlayGame {
    /// Game of `seed`, searched with `search`; the first `sampled_moves`
    /// moves are drawn in proportion to visits.
    #[must_use]
    pub fn new(search: SearchConfig, sampled_moves: u32, seed: u64) -> Self {
        let game = Game::new(seed);
        let session = SearchSession::new(search, game.clone(), ChaCha8Rng::seed_from_u64(seed));
        Self {
            search,
            sampled_moves,
            game,
            chooser: ChaCha8Rng::seed_from_u64(seed),
            session: Some(session),
            visited: Vec::new(),
        }
    }

    /// Next leaf to evaluate, playing every move whose search is complete;
    /// `None` once the game is over.
    pub fn request(&mut self) -> Option<LeafRequest> {
        loop {
            if let Some(request) = self.session.as_mut()?.request() {
                return Some(request);
            }
            self.play_searched_move();
        }
    }

    /// Answers the last request.
    ///
    /// # Panics
    ///
    /// If no request is pending.
    pub fn resolve(&mut self, evaluation: &Evaluation) {
        self.session
            .as_mut()
            .expect("a leaf was requested")
            .resolve(evaluation);
    }

    /// One sample per move, valued with [`value_target`].
    ///
    /// # Panics
    ///
    /// If the game is not over.
    #[must_use]
    pub fn into_samples(self) -> Vec<Sample> {
        let outcome = self.game.outcome().expect("samples are taken at the end");
        let result = Value::from_outcome(outcome);
        self.visited
            .into_iter()
            .map(|(position, policy, mover, searched)| Sample {
                position,
                policy,
                value: value_target(result.for_player(mover) as f32, searched),
                margin: Some(final_margin(&self.game, mover)),
            })
            .collect()
    }

    /// Plays the move chosen by the finished search and starts the next one.
    fn play_searched_move(&mut self) {
        let session = self.session.take().expect("a search is running");
        let report = session.report();
        let chosen = if (self.visited.len() as u64) < u64::from(self.sampled_moves) {
            sample_by_visits(&report, &mut self.chooser)
        } else {
            report.best_move()
        };
        let Some(chosen) = chosen else {
            return;
        };
        let mover = self.game.current_player();
        self.visited.push((
            encode(&self.game),
            visit_shares(&report),
            mover,
            report.value() as f32,
        ));
        self.game.play(chosen).expect("search returns legal moves");
        self.session = Some(SearchSession::new(
            self.search,
            self.game.clone(),
            session.into_rng(),
        ));
    }
}

/// Value target from the final `result` and the `searched` root value, both
/// for the mover. The result alone is noisy: one lucky draw of tiles decides
/// it, and the network learns which games were won rather than why.
#[must_use]
pub fn value_target(result: f32, searched: f32) -> f32 {
    f32::midpoint(result, searched)
}

/// Share of root visits per move slot.
fn visit_shares(report: &SearchReport) -> [f32; MOVE_SLOTS] {
    let total: u32 = report.moves.iter().map(|stats| stats.visits).sum();
    let mut shares = [0.0; MOVE_SLOTS];
    for stats in &report.moves {
        shares[slot_of(stats.candidate)] = stats.visits as f32 / total.max(1) as f32;
    }
    shares
}

/// A root move drawn with probability proportional to its visits.
fn sample_by_visits(report: &SearchReport, chooser: &mut ChaCha8Rng) -> Option<Move> {
    let total: u64 = report
        .moves
        .iter()
        .map(|stats| u64::from(stats.visits))
        .sum();
    if total == 0 {
        return report.best_move();
    }
    let mut rank = chooser.next_u64() % total;
    report.moves.iter().find_map(|stats| {
        let visits = u64::from(stats.visits);
        if rank < visits {
            return Some(stats.candidate);
        }
        rank -= visits;
        None
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONFIG: SelfPlayConfig = SelfPlayConfig {
        iterations: 30,
        sampled_moves: 4,
    };

    #[test]
    fn policy_targets_are_distributions() {
        for sample in play_game(CONFIG, 1) {
            let total: f32 = sample.policy.iter().sum();

            assert!((total - 1.0).abs() < 1e-4, "policy sums to {total}");
        }
    }

    #[test]
    fn value_target_is_halfway_between_result_and_search() {
        assert!((value_target(1.0, 0.6) - 0.8).abs() < 1e-6);
        assert!((value_target(0.0, 0.6) - 0.3).abs() < 1e-6);
    }

    #[test]
    fn values_mix_the_search_into_the_result() {
        let samples = play_game(CONFIG, 2);

        assert!(
            samples
                .iter()
                .all(|sample| (0.0..=1.0).contains(&sample.value))
        );
        assert!(
            samples
                .iter()
                .any(|sample| ![0.0, 0.5, 1.0].contains(&sample.value))
        );
    }

    #[test]
    fn both_sides_are_recorded_with_opposite_results() {
        let samples = play_game(CONFIG, 3);

        let winning = samples.iter().filter(|sample| sample.value > 0.5).count();
        let losing = samples.iter().filter(|sample| sample.value < 0.5).count();
        assert!(winning > 0 && losing > 0);
    }

    #[test]
    fn both_sides_carry_opposite_final_margins() {
        let margins: Vec<f32> = play_game(CONFIG, 3)
            .iter()
            .map(|sample| sample.margin.expect("self-play knows the final scores"))
            .collect();

        let first = margins[0];
        assert!(first.abs() > 0.0);
        assert!(
            margins
                .iter()
                .all(|margin| (margin - first).abs() < 1e-6 || (margin + first).abs() < 1e-6)
        );
        assert!(margins.iter().any(|margin| (margin + first).abs() < 1e-6));
    }

    const CONCURRENT: ConcurrentConfig = ConcurrentConfig {
        search: SearchConfig {
            iterations: 12,
            exploration: 1.5,
            selection: azul_mcts::Selection::Puct,
            root_noise: None,
        },
        sampled_moves: 4,
        concurrency: 3,
    };

    /// Deterministic leaf judge: heuristic value, uniform priors.
    fn judge(request: &LeafRequest) -> Evaluation {
        let share = 1.0 / request.moves.len().max(1) as f32;
        Evaluation {
            value: azul_mcts::heuristic::position_value(&request.game),
            priors: vec![share; request.moves.len()],
        }
    }

    fn alone(seed: u64) -> Vec<Sample> {
        let mut game = SelfPlayGame::new(CONCURRENT.search, CONCURRENT.sampled_moves, seed);
        while let Some(request) = game.request() {
            game.resolve(&judge(&request));
        }
        game.into_samples()
    }

    fn concurrently(seeds: std::ops::Range<u64>) -> (Vec<(u64, Vec<Sample>)>, usize) {
        let mut finished = Vec::new();
        let mut largest_batch = 0;
        play_concurrently(
            CONCURRENT,
            seeds,
            |requests| {
                largest_batch = largest_batch.max(requests.len());
                requests.iter().map(judge).collect()
            },
            |seed, samples| finished.push((seed, samples)),
        );
        (finished, largest_batch)
    }

    #[test]
    fn concurrent_games_match_games_played_alone() {
        let (mut finished, _) = concurrently(10..17);
        finished.sort_by_key(|(seed, _)| *seed);

        let seeds: Vec<u64> = finished.iter().map(|(seed, _)| *seed).collect();
        assert_eq!(seeds, (10..17).collect::<Vec<_>>());
        for (seed, samples) in finished {
            assert_eq!(samples, alone(seed), "seed {seed}");
        }
    }

    #[test]
    fn batches_never_exceed_the_concurrency() {
        let (_, largest_batch) = concurrently(0..7);

        assert_eq!(largest_batch, CONCURRENT.concurrency);
    }

    #[test]
    fn same_seed_gives_same_samples() {
        assert_eq!(play_game(CONFIG, 4), play_game(CONFIG, 4));
    }
}
