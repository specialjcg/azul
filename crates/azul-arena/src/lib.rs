//! Matches between Azul agents, with alternating seats.

mod spec;

use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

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

/// Plays `games` games on `workers` threads, the agents of game `seed`
/// built by the factories from that seed. The contender moves first in even
/// games, second in odd ones. The result does not depend on `workers`.
pub fn play_match(
    contender: impl Fn(u64) -> Box<dyn Agent> + Sync,
    opponent: impl Fn(u64) -> Box<dyn Agent> + Sync,
    games: u64,
    workers: usize,
) -> MatchResult {
    let next_seed = AtomicU64::new(0);
    let worker = || {
        let mut result = MatchResult::default();
        loop {
            let seed = next_seed.fetch_add(1, Ordering::Relaxed);
            if seed >= games {
                return result;
            }
            result.record(play_seeded_game(&contender, &opponent, seed));
        }
    };
    thread::scope(|scope| {
        let handles: Vec<_> = (0..workers.max(1)).map(|_| scope.spawn(worker)).collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("arena worker panicked"))
            .fold(MatchResult::default(), MatchResult::merge)
    })
}

/// Result of game `seed` for the contender.
fn play_seeded_game(
    contender: &impl Fn(u64) -> Box<dyn Agent>,
    opponent: &impl Fn(u64) -> Box<dyn Agent>,
    seed: u64,
) -> GameResult {
    let mut contender_agent = contender(seed);
    let mut opponent_agent = opponent(seed);
    let contender_agent: &mut dyn Agent = contender_agent.as_mut();
    let opponent_agent: &mut dyn Agent = opponent_agent.as_mut();
    let contender_moves_first = seed.is_multiple_of(2);
    let (seats, contender_seat) = if contender_moves_first {
        ([contender_agent, opponent_agent], PlayerId::First)
    } else {
        ([opponent_agent, contender_agent], PlayerId::Second)
    };
    match play_game(seats, seed) {
        Outcome::Winner(winner) if winner == contender_seat => GameResult::Win,
        Outcome::Winner(_) => GameResult::Loss,
        Outcome::Draw => GameResult::Draw,
    }
}

/// One game from the contender's point of view.
enum GameResult {
    Win,
    Loss,
    Draw,
}

impl MatchResult {
    fn record(&mut self, game: GameResult) {
        match game {
            GameResult::Win => self.contender_wins += 1,
            GameResult::Loss => self.opponent_wins += 1,
            GameResult::Draw => self.draws += 1,
        }
    }

    const fn merge(self, other: Self) -> Self {
        Self {
            contender_wins: self.contender_wins + other.contender_wins,
            opponent_wins: self.opponent_wins + other.opponent_wins,
            draws: self.draws + other.draws,
        }
    }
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
        let result = play_match(random, random, 6, 1);

        assert_eq!(result.games(), 6);
    }

    #[test]
    fn workers_do_not_change_the_result() {
        assert_eq!(
            play_match(random, random, 9, 4),
            play_match(random, random, 9, 1)
        );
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
