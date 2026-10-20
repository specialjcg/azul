use azul_engine::{Game, Move};
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;

use crate::evaluator::random_index;
use crate::{Evaluator, Mcts};

/// Something that picks a move.
pub trait Agent {
    /// Move to play, `None` once the game is over.
    fn choose(&mut self, game: &Game) -> Option<Move>;
}

/// Plays a uniformly random legal move.
#[derive(Debug, Clone)]
pub struct RandomAgent {
    rng: ChaCha8Rng,
}

impl RandomAgent {
    /// Agent whose choices are determined by `seed`.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self {
            rng: ChaCha8Rng::seed_from_u64(seed),
        }
    }
}

impl Agent for RandomAgent {
    fn choose(&mut self, game: &Game) -> Option<Move> {
        let moves = game.legal_moves();
        if moves.is_empty() {
            return None;
        }
        Some(moves[random_index(&mut self.rng, moves.len())])
    }
}

/// Plays the most visited move of a tree search.
#[derive(Debug, Clone)]
pub struct MctsAgent<E> {
    search: Mcts<E>,
}

impl<E: Evaluator> MctsAgent<E> {
    /// Agent backed by `search`.
    #[must_use]
    pub const fn new(search: Mcts<E>) -> Self {
        Self { search }
    }
}

impl<E: Evaluator> Agent for MctsAgent<E> {
    fn choose(&mut self, game: &Game) -> Option<Move> {
        self.search.search(game).best_move()
    }
}
