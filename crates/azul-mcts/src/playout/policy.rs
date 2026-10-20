use azul_engine::{Game, Move};
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;

use crate::random::random_index;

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
