//! Bonus added to the network's move logits before their softmax: the one
//! function `funsearch/` evolves, written in [`candidate`] and checked here.

use std::sync::atomic::{AtomicU64, Ordering};

use azul_engine::{Game, Move};

mod candidate;

/// Largest bonus kept, in logits: beyond, the network no longer has a say.
pub const MAX_BONUS: f32 = 10.0;

static CALLS: AtomicU64 = AtomicU64::new(0);
static REPAIRS: AtomicU64 = AtomicU64::new(0);

/// Bonus of each of `moves` in `game`, clamped to ±[`MAX_BONUS`].
///
/// A candidate answer of the wrong length or with a value that is not
/// finite becomes zeros, the network's own priors, and counts as a repair.
#[must_use]
pub fn bonus(game: &Game, moves: &[Move]) -> Vec<f32> {
    CALLS.fetch_add(1, Ordering::Relaxed);
    let raw = candidate::bonus(game, moves);
    if raw.len() != moves.len() || raw.iter().any(|value| !value.is_finite()) {
        REPAIRS.fetch_add(1, Ordering::Relaxed);
        return vec![0.0; moves.len()];
    }
    raw.into_iter()
        .map(|value| value.clamp(-MAX_BONUS, MAX_BONUS))
        .collect()
}

/// Calls of [`bonus`] so far.
#[must_use]
pub fn calls() -> u64 {
    CALLS.load(Ordering::Relaxed)
}

/// Calls of [`bonus`] whose candidate answer had to be replaced.
#[must_use]
pub fn repairs() -> u64 {
    REPAIRS.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn answers_one_finite_bonus_per_move() {
        let game = Game::with_players(2, 7).expect("two players");
        let moves = game.legal_moves();
        let bonuses = bonus(&game, &moves);
        assert_eq!(bonuses.len(), moves.len());
        assert!(bonuses.iter().all(|value| value.abs() <= MAX_BONUS));
    }
}
