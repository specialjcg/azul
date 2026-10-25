use azul_engine::{Game, Move};
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;

use crate::random::random_index;
use crate::{Evaluator, Mcts, PlayoutPolicy};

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

/// Plays the move a [`PlayoutPolicy`] picks, without searching.
#[derive(Debug, Clone)]
pub struct PolicyAgent<P> {
    policy: P,
}

impl<P: PlayoutPolicy> PolicyAgent<P> {
    /// Agent following `policy`.
    #[must_use]
    pub const fn new(policy: P) -> Self {
        Self { policy }
    }
}

impl<P: PlayoutPolicy> Agent for PolicyAgent<P> {
    fn choose(&mut self, game: &Game) -> Option<Move> {
        let moves = game.legal_moves();
        (!moves.is_empty()).then(|| self.policy.pick(game, &moves))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GreedyPolicy;

    #[test]
    fn policy_agent_plays_a_legal_move() {
        let game = Game::with_players(3, 1).expect("valid player count");
        let mut agent = PolicyAgent::new(GreedyPolicy::new(2, 0.0));

        let chosen = agent.choose(&game).expect("game is not over");

        assert!(game.legal_moves().contains(&chosen));
    }

    #[test]
    fn policy_agent_has_no_move_once_the_game_is_over() {
        let mut game = Game::new(3);
        while let Some(&chosen) = game.legal_moves().first() {
            game.play(chosen).expect("legal move");
        }
        let mut agent = PolicyAgent::new(GreedyPolicy::new(4, 0.0));

        assert_eq!(agent.choose(&game), None);
    }
}
