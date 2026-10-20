use azul_engine::{Game, Move};

use crate::Value;

/// What an evaluator thinks of a leaf.
#[derive(Debug, Clone, PartialEq)]
pub struct Evaluation {
    /// Expected result.
    pub value: Value,
    /// One prior per leaf move, in the order given; empty for no preference.
    pub priors: Vec<f32>,
}

/// Estimates a leaf: who wins, and optionally which moves look promising.
pub trait Evaluator {
    /// Judges `game`, whose moves inside the tree are `moves` (empty at the
    /// end of a round). `game` may be consumed freely.
    fn evaluate(&mut self, game: Game, moves: &[Move]) -> Evaluation;
}
