use azul_engine::Game;
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::{Rng, SeedableRng};

use crate::Value;

/// Estimates who wins from a position.
pub trait Evaluator {
    /// Value of `game` for the first player. `game` may be consumed freely.
    fn evaluate(&mut self, game: Game) -> Value;
}

/// Plays uniformly random legal moves until the end of the game.
#[derive(Debug, Clone)]
pub struct RandomPlayout {
    rng: ChaCha8Rng,
}

impl RandomPlayout {
    /// Playout whose move choices are determined by `seed`.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self {
            rng: ChaCha8Rng::seed_from_u64(seed),
        }
    }
}

impl Evaluator for RandomPlayout {
    fn evaluate(&mut self, mut game: Game) -> Value {
        loop {
            let moves = game.legal_moves();
            if moves.is_empty() {
                break;
            }
            let chosen = moves[random_index(&mut self.rng, moves.len())];
            game.play(chosen).expect("legal moves are playable");
        }
        Value::from_outcome(
            game.outcome()
                .expect("no legal move only once the game is over"),
        )
    }
}

/// Uniform index in `0..length`; `length` must not be zero.
pub(crate) fn random_index(rng: &mut ChaCha8Rng, length: usize) -> usize {
    // Modulo bias is negligible: at most a few hundred moves against 2^64.
    let length = length as u64;
    (rng.next_u64() % length) as usize
}

#[cfg(test)]
mod tests {
    use azul_engine::PlayerId;

    use super::*;

    #[test]
    fn random_playout_of_finished_game_returns_its_outcome() {
        let mut finisher = RandomPlayout::new(1);
        let mut game = Game::new(2);
        while let Some(&chosen) = game.legal_moves().first() {
            game.play(chosen).expect("legal move");
        }
        let expected = Value::from_outcome(game.outcome().expect("game is over"));

        assert_eq!(finisher.evaluate(game), expected);
    }

    #[test]
    fn random_playout_returns_a_game_result() {
        let value = RandomPlayout::new(3).evaluate(Game::new(4));

        assert!([0.0, 0.5, 1.0].contains(&value.for_player(PlayerId::First)));
    }
}
