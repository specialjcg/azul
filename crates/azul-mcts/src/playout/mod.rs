//! Simulations run from the leaves of the tree.

mod policy;

use azul_engine::{Game, Move};

pub use policy::{GreedyPolicy, PlayoutPolicy, UniformPolicy};

use crate::heuristic::position_value;
use crate::{Evaluation, Evaluator, Value};

/// How far a playout goes before judging the position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Horizon {
    /// Until the game is over: exact result, slow.
    GameEnd,
    /// Until this many new rounds have started, then [`position_value`].
    Rounds(u8),
}

/// Plays moves chosen by a [`PlayoutPolicy`] up to a [`Horizon`].
#[derive(Debug, Clone)]
pub struct Playout<P> {
    policy: P,
    horizon: Horizon,
}

impl<P: PlayoutPolicy> Playout<P> {
    /// Playout driven by `policy`, stopping at `horizon`.
    #[must_use]
    pub const fn new(policy: P, horizon: Horizon) -> Self {
        Self { policy, horizon }
    }

    /// Plays until the horizon or the end of the game, returning the final state.
    fn play_out(&mut self, mut game: Game) -> Game {
        let stop_round = match self.horizon {
            Horizon::GameEnd => None,
            Horizon::Rounds(rounds) => Some(game.round().saturating_add(rounds)),
        };
        while stop_round.is_none_or(|round| game.round() < round) {
            let moves = game.legal_moves();
            if moves.is_empty() {
                break;
            }
            let chosen = self.policy.pick(&game, &moves);
            game.play(chosen).expect("policies pick legal moves");
        }
        game
    }
}

impl Playout<UniformPolicy> {
    /// Uniformly random playout to the end of the game.
    #[must_use]
    pub fn random(seed: u64) -> Self {
        Self::new(UniformPolicy::new(seed), Horizon::GameEnd)
    }
}

impl<P: PlayoutPolicy> Evaluator for Playout<P> {
    fn evaluate(&mut self, game: Game, _moves: &[Move]) -> Evaluation {
        let final_state = self.play_out(game);
        let value = final_state
            .outcome()
            .map_or_else(|| position_value(&final_state), Value::from_outcome);
        Evaluation {
            value,
            priors: Vec::new(),
        }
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

        assert_eq!(finisher.evaluate(game, &[]).value, expected);
    }

    fn greedy(horizon: Horizon) -> Playout<GreedyPolicy> {
        Playout::new(GreedyPolicy::new(5, 0.1), horizon)
    }

    #[test]
    fn round_horizon_stops_when_next_round_starts() {
        let final_state = greedy(Horizon::Rounds(1)).play_out(Game::new(6));

        assert_eq!(final_state.round(), 2);
    }

    #[test]
    fn zero_round_horizon_judges_the_position_as_is() {
        let value = greedy(Horizon::Rounds(0)).evaluate(Game::new(7), &[]).value;

        assert_eq!(value, position_value(&Game::new(7)));
    }

    #[test]
    fn game_end_horizon_plays_to_the_outcome() {
        let final_state = greedy(Horizon::GameEnd).play_out(Game::new(8));

        assert!(final_state.outcome().is_some());
    }

    #[test]
    fn random_playout_returns_a_game_result() {
        let value = Playout::random(3).evaluate(Game::new(4), &[]).value;

        assert!([0.0, 0.5, 1.0].contains(&value.for_player(PlayerId::First)));
    }
}
