use azul_engine::Game;

use crate::Value;

/// Estimates who wins from a position.
pub trait Evaluator {
    /// Value of `game` for the first player. `game` may be consumed freely.
    fn evaluate(&mut self, game: Game) -> Value;
}
