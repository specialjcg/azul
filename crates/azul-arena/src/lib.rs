//! Matches between Azul agents, with alternating seats.

mod spec;

use azul_engine::{Game, Outcome, PlayerId};
use azul_mcts::Agent;

pub use spec::{AgentSpec, InvalidAgentSpec, PlayoutSpec, PolicyKind, PreparedAgent};

/// Tally of a match, from the contender's point of view.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MatchResult {
    /// Games won by the contender.
    pub contender_wins: u32,
    /// Games won by the opponent.
    pub opponent_wins: u32,
    /// Drawn games.
    pub draws: u32,
}

impl MatchResult {
    /// Games played.
    #[must_use]
    pub const fn games(&self) -> u32 {
        self.contender_wins + self.opponent_wins + self.draws
    }

    /// Contender score rate, a draw counting half, in `0.0..=1.0`.
    #[must_use]
    pub fn contender_score_rate(&self) -> f64 {
        let games = f64::from(self.games().max(1));
        (f64::from(self.contender_wins) + f64::from(self.draws) / 2.0) / games
    }
}

/// Plays one game; `seats[0]` moves first.
///
/// # Panics
///
/// Panics if an agent returns no move or an illegal one, which is a bug.
pub fn play_game(seats: [&mut dyn Agent; 2], seed: u64) -> Outcome {
    let mut game = Game::new(seed);
    let [first, second] = seats;
    while game.outcome().is_none() {
        let agent: &mut dyn Agent = match game.current_player() {
            PlayerId::First => first,
            PlayerId::Second => second,
        };
        let chosen = agent.choose(&game).expect("game is not over");
        game.play(chosen).expect("agents play legal moves");
    }
    game.outcome().expect("loop ends when the game is over")
}

/// Plays `games` games, game `seed` built by the factories from that seed.
/// The contender moves first in even games, second in odd ones.
pub fn play_match(
    mut contender: impl FnMut(u64) -> Box<dyn Agent>,
    mut opponent: impl FnMut(u64) -> Box<dyn Agent>,
    games: u64,
) -> MatchResult {
    let mut result = MatchResult::default();
    for seed in 0..games {
        let mut contender_agent = contender(seed);
        let mut opponent_agent = opponent(seed);
        let contender_agent: &mut dyn Agent = contender_agent.as_mut();
        let opponent_agent: &mut dyn Agent = opponent_agent.as_mut();
        let contender_moves_first = seed % 2 == 0;
        let (seats, contender_seat) = if contender_moves_first {
            ([contender_agent, opponent_agent], PlayerId::First)
        } else {
            ([opponent_agent, contender_agent], PlayerId::Second)
        };
        match play_game(seats, seed) {
            Outcome::Winner(winner) if winner == contender_seat => result.contender_wins += 1,
            Outcome::Winner(_) => result.opponent_wins += 1,
            Outcome::Draw => result.draws += 1,
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use azul_mcts::RandomAgent;

    use super::*;

    fn random(seed: u64) -> Box<dyn Agent> {
        Box::new(RandomAgent::new(seed))
    }

    #[test]
    fn match_plays_every_game() {
        let result = play_match(random, random, 6);

        assert_eq!(result.games(), 6);
    }

    #[test]
    fn score_rate_counts_draws_as_half() {
        let result = MatchResult {
            contender_wins: 1,
            opponent_wins: 1,
            draws: 2,
        };

        assert!((result.contender_score_rate() - 0.5).abs() < f64::EPSILON);
    }

    #[test]
    fn game_between_random_agents_ends() {
        let mut first = RandomAgent::new(1);
        let mut second = RandomAgent::new(2);

        let outcome = play_game([&mut first, &mut second], 3);

        assert!(matches!(outcome, Outcome::Winner(_) | Outcome::Draw));
    }
}
