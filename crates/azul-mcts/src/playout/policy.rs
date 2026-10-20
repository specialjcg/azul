use azul_engine::{Destination, Game, Move, PlayerId, Source};
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;

use crate::random::{random_index, random_unit};

const FLOOR_TILE_COST: i32 = 2;
const LINE_COMPLETION_BONUS: i32 = 2;
const FIRST_PLAYER_TOKEN_COST: i32 = 1;

/// Chooses moves during a playout. Must be cheap: it runs at every simulated turn.
pub trait PlayoutPolicy {
    /// One of `moves`, which are the legal moves of `game` and never empty.
    fn pick(&mut self, game: &Game, moves: &[Move]) -> Move;
}

/// Uniformly random moves.
#[derive(Debug, Clone)]
pub struct UniformPolicy {
    rng: ChaCha8Rng,
}

impl UniformPolicy {
    /// Policy whose choices are determined by `seed`.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self {
            rng: ChaCha8Rng::seed_from_u64(seed),
        }
    }
}

impl PlayoutPolicy for UniformPolicy {
    fn pick(&mut self, _game: &Game, moves: &[Move]) -> Move {
        moves[random_index(&mut self.rng, moves.len())]
    }
}

/// Mostly greedy moves: fill pattern lines without overflow, finish them,
/// stay off the floor. A share of random moves keeps playouts varied.
#[derive(Debug, Clone)]
pub struct GreedyPolicy {
    rng: ChaCha8Rng,
    exploration_rate: f64,
}

impl GreedyPolicy {
    /// Policy playing a random move with probability `exploration_rate`
    /// (clamped to `0.0..=1.0`), the most desirable one otherwise.
    #[must_use]
    pub fn new(seed: u64, exploration_rate: f64) -> Self {
        Self {
            rng: ChaCha8Rng::seed_from_u64(seed),
            exploration_rate: exploration_rate.clamp(0.0, 1.0),
        }
    }
}

impl PlayoutPolicy for GreedyPolicy {
    fn pick(&mut self, game: &Game, moves: &[Move]) -> Move {
        if random_unit(&mut self.rng) < self.exploration_rate {
            return moves[random_index(&mut self.rng, moves.len())];
        }
        *moves
            .iter()
            .max_by_key(|&&candidate| desirability(game, candidate))
            .expect("playout policies are never given an empty move list")
    }
}

/// Tiles placed usefully, plus a bonus for finishing a line, minus what
/// falls to the floor and the cost of taking the first player token.
fn desirability(game: &Game, candidate: Move) -> i32 {
    let amount = i32::from(game.tiles(candidate.source).count(candidate.color));
    let placement = match candidate.destination {
        Destination::Floor => -FLOOR_TILE_COST * amount,
        Destination::PatternLine(row) => {
            let lines = game.board(game.current_player()).pattern_lines();
            let already_placed = lines.content(row).map_or(0, |(_, count)| count);
            let free_slots = i32::from(row.capacity() - already_placed);
            let placed = amount.min(free_slots);
            let completion = if placed == free_slots {
                LINE_COMPLETION_BONUS
            } else {
                0
            };
            placed + completion - FLOOR_TILE_COST * (amount - placed)
        }
    };
    let takes_token = candidate.source == Source::Center && is_token_in_center(game);
    placement
        - if takes_token {
            FIRST_PLAYER_TOKEN_COST
        } else {
            0
        }
}

fn is_token_in_center(game: &Game) -> bool {
    [PlayerId::First, PlayerId::Second]
        .into_iter()
        .all(|player| !game.board(player).floor().has_first_player_token())
}

#[cfg(test)]
mod tests {
    use super::*;

    const SEEDS: std::ops::Range<u64> = 0..20;

    fn greedy_choice(game: &Game) -> Move {
        GreedyPolicy::new(0, 0.0).pick(game, &game.legal_moves())
    }

    #[test]
    fn greedy_policy_stays_off_the_floor_when_a_line_fits() {
        for seed in SEEDS {
            let chosen = greedy_choice(&Game::new(seed));

            assert_ne!(chosen.destination, Destination::Floor, "seed {seed}");
        }
    }

    #[test]
    fn greedy_policy_finishes_a_line_without_overflow() {
        for seed in SEEDS {
            let game = Game::new(seed);

            let chosen = greedy_choice(&game);

            let Destination::PatternLine(row) = chosen.destination else {
                panic!("seed {seed}: greedy move went to the floor");
            };
            assert_eq!(
                game.tiles(chosen.source).count(chosen.color),
                row.capacity(),
                "seed {seed}"
            );
        }
    }

    #[test]
    fn full_exploration_still_picks_a_legal_move() {
        let game = Game::new(1);
        let moves = game.legal_moves();

        let chosen = GreedyPolicy::new(2, 1.0).pick(&game, &moves);

        assert!(moves.contains(&chosen));
    }
}
