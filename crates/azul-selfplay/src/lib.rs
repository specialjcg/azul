//! Self-play: the search plays both sides and every position becomes a
//! training sample (search visit shares as policy, final result as value).

use azul_encoding::{MOVE_SLOTS, Sample, encode, slot_of};
use azul_engine::{Game, Move};
use azul_mcts::{GreedyPolicy, Horizon, Mcts, Playout, SearchConfig, SearchReport, Value};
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
    let mut search = searcher(config.iterations, seed);
    let mut chooser = ChaCha8Rng::seed_from_u64(seed);
    let mut game = Game::new(seed);
    let mut visited = Vec::new();
    for move_number in 0.. {
        let report = search.search(&game);
        let chosen = if move_number < config.sampled_moves {
            sample_by_visits(&report, &mut chooser)
        } else {
            report.best_move()
        };
        let Some(chosen) = chosen else {
            break;
        };
        visited.push((encode(&game), visit_shares(&report), game.current_player()));
        game.play(chosen).expect("search returns legal moves");
    }
    let result = Value::from_outcome(game.outcome().expect("search stops only at the end"));
    visited
        .into_iter()
        .map(|(position, policy, mover)| Sample {
            position,
            policy,
            value: result.for_player(mover) as f32,
        })
        .collect()
}

/// The strongest measured setting: greedy playouts stopped after one round.
fn searcher(iterations: u32, seed: u64) -> Mcts<Playout<GreedyPolicy>> {
    let config = SearchConfig {
        iterations,
        ..SearchConfig::default()
    };
    let policy = GreedyPolicy::new(seed, GreedyPolicy::DEFAULT_EXPLORATION_RATE);
    Mcts::new(config, Playout::new(policy, Horizon::Rounds(1)), seed)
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
    fn values_are_game_results() {
        for sample in play_game(CONFIG, 2) {
            assert!(
                [0.0, 0.5, 1.0].contains(&sample.value),
                "value {}",
                sample.value
            );
        }
    }

    #[test]
    fn both_sides_are_recorded_with_opposite_results() {
        let samples = play_game(CONFIG, 3);

        let wins = samples.iter().filter(|sample| sample.value == 1.0).count();
        let losses = samples.iter().filter(|sample| sample.value == 0.0).count();
        let draws = samples.iter().filter(|sample| sample.value == 0.5).count();
        assert!(draws == samples.len() || (wins > 0 && losses > 0));
    }

    #[test]
    fn same_seed_gives_same_samples() {
        assert_eq!(play_game(CONFIG, 4), play_game(CONFIG, 4));
    }
}
