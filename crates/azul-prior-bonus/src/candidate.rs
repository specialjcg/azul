//! The candidate under evaluation. `funsearch/` overwrites this file; the
//! default adds nothing, leaving the network's priors as they are.

use azul_engine::{Game, Move};

/// Bonus in logits of each of `moves`, in the same order.
pub fn bonus(_game: &Game, moves: &[Move]) -> Vec<f32> {
    vec![0.0; moves.len()]
}
