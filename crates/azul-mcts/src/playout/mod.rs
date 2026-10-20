//! Simulations run from the leaves of the tree.

mod policy;

use azul_engine::Game;

pub use policy::{PlayoutPolicy, UniformPolicy};

use crate::{Evaluator, Value};

/// Plays moves chosen by a [`PlayoutPolicy`] until the end of the game.
#[derive(Debug, Clone)]
pub struct Playout<P> {
    policy: P,
}

impl<P: PlayoutPolicy> Playout<P> {
    /// Playout driven by `policy`.
    #[must_use]
    pub const fn new(policy: P) -> Self {
        Self { policy }
    }
}

impl Playout<UniformPolicy> {
    /// Uniformly random playout to the end of the game.
    #[must_use]
    pub fn random(seed: u64) -> Self {
        Self::new(UniformPolicy::new(seed))
    }
}

impl<P: PlayoutPolicy> Evaluator for Playout<P> {
    fn evaluate(&mut self, mut game: Game) -> Value {
        loop {
            let moves = game.legal_moves();
            if moves.is_empty() {
                break;
            }
            let chosen = self.policy.pick(&game, &moves);
            game.play(chosen).expect("policies pick legal moves");
        }
        Value::from_outcome(
            game.outcome()
                .expect("no legal move only once the game is over"),
        )
    }
}

#[cfg(test)]
mod tests {
    use azul_engine::PlayerId;

    use super::*;

    #[test]
    fn playout_of_finished_game_returns_its_outcome() {
        let mut finisher = Playout::random(1);
        let mut game = Game::new(2);
        while let Some(&chosen) = game.legal_moves().first() {
            game.play(chosen).expect("legal move");
        }
        let expected = Value::from_outcome(game.outcome().expect("game is over"));

        assert_eq!(finisher.evaluate(game), expected);
    }

    #[test]
    fn random_playout_returns_a_game_result() {
        let value = Playout::random(3).evaluate(Game::new(4));

        assert!([0.0, 0.5, 1.0].contains(&value.for_player(PlayerId::First)));
    }
}
