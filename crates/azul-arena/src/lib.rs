//! Matches between Azul agents, with alternating seats.

mod batched;
mod spec;
mod sprt;

use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;

use azul_engine::{Game, PlayerId};
use azul_mcts::Agent;

pub use batched::{BatchedConfig, Side, play_batched_match};
pub use spec::{AgentSpec, InvalidAgentSpec, PlayoutSpec, PolicyKind, PreparedAgent};
pub use sprt::{Sprt, Verdict};

/// Seed distance between the two sides of a game, so they never mirror
/// each other's randomness.
pub const OPPONENT_SEED_OFFSET: u64 = 1 << 32;

/// Seed distance between two opponents of the same game.
const OPPONENT_SEED_STRIDE: u64 = 1 << 48;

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

    /// Half-width of the 95 % confidence interval of the score rate.
    #[must_use]
    pub fn score_margin(&self) -> f64 {
        let games = f64::from(self.games().max(1));
        let rate = self.contender_score_rate();
        let variance = (f64::from(self.contender_wins) * (1.0 - rate).powi(2)
            + f64::from(self.draws) * (0.5 - rate).powi(2)
            + f64::from(self.opponent_wins) * rate.powi(2))
            / games;
        1.96 * (variance / games).sqrt()
    }
}

/// Plays one game, one seat per agent; `seats[0]` moves first.
///
/// # Panics
///
/// Panics unless there are two to four seats, or if an agent returns no move
/// or an illegal one, which is a bug.
pub fn play_game(seats: &mut [Box<dyn Agent>], seed: u64) -> Game {
    let players = u8::try_from(seats.len()).expect("a few seats");
    let mut game = Game::with_players(players, seed).expect("two to four seats");
    while game.outcome().is_none() {
        let agent = &mut seats[game.current_player().index()];
        let chosen = agent.choose(&game).expect("game is not over");
        game.play(chosen).expect("agents play legal moves");
    }
    game
}

/// Two-player [`play_table_match`]: games go in pairs dealt alike (see
/// [`deal_seed`]), the contender moving first in even games, second in odd
/// ones.
pub fn play_match(
    contender: impl Fn(u64) -> Box<dyn Agent> + Sync,
    opponent: impl Fn(u64) -> Box<dyn Agent> + Sync,
    games: u64,
    workers: usize,
) -> MatchResult {
    play_table_match(contender, opponent, 2, games, workers)
}

/// Plays `games` games of `players` on `workers` threads: the contender
/// against `players - 1` opponents, the agents of game `seed` built by the
/// factories from that seed. Games go in runs of `players` dealt alike, the
/// contender taking each seat in turn. The result does not depend on
/// `workers`.
pub fn play_table_match(
    contender: impl Fn(u64) -> Box<dyn Agent> + Sync,
    opponent: impl Fn(u64) -> Box<dyn Agent> + Sync,
    players: u8,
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
            result.record(play_seeded_game(&contender, &opponent, players, seed));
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

/// Result of game `seed` of `players` for the contender.
fn play_seeded_game(
    contender: &impl Fn(u64) -> Box<dyn Agent>,
    opponent: &impl Fn(u64) -> Box<dyn Agent>,
    players: u8,
    seed: u64,
) -> GameResult {
    let (deal, contender_seat) = seating(seed, players);
    let mut opponent_seeds = (0..).map(|rank| seed + rank * OPPONENT_SEED_STRIDE);
    let mut seats: Vec<Box<dyn Agent>> = (0..players)
        .map(|seat| {
            if usize::from(seat) == contender_seat.index() {
                contender(seed)
            } else {
                opponent(opponent_seeds.next().expect("endless seeds"))
            }
        })
        .collect();
    GameResult::new(&play_game(&mut seats, deal), contender_seat)
}

/// Seed of the tiles of game `game` of `players`, and the contender's seat:
/// the `players` games of a run share their deal, so luck in the draws
/// cancels out once the contender has sat at every seat.
fn seating(game: u64, players: u8) -> (u64, PlayerId) {
    let players = u64::from(players);
    let seat = u8::try_from(game % players).expect("fewer seats than u8::MAX");
    (
        game / players,
        PlayerId::new(seat).expect("seat of a valid player count"),
    )
}

/// Seed of the tiles of two-player game `game`: both games of a pair share
/// it, so luck in the draws cancels out once each side has moved first.
#[must_use]
pub fn deal_seed(game: u64) -> u64 {
    seating(game, 2).0
}

/// Seat of the contender in two-player game `game`: first in even games.
fn contender_seat(game: u64) -> PlayerId {
    seating(game, 2).1
}

/// One game from the contender's point of view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GameResult {
    Win,
    Loss,
    Draw,
}

impl GameResult {
    /// Result of the finished `game` for the player at `contender_seat`.
    fn new(game: &Game, contender_seat: PlayerId) -> Self {
        let leaders = game.leaders();
        match leaders[..] {
            [winner] if winner == contender_seat => Self::Win,
            _ if leaders.contains(&contender_seat) => Self::Draw,
            _ => Self::Loss,
        }
    }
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
    use azul_nn::{AzulNet, ModelConfig, NetworkEvaluator, default_device};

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
    fn games_of_a_pair_share_their_deal_and_swap_seats() {
        assert_eq!(deal_seed(6), deal_seed(7));
        assert_ne!(deal_seed(7), deal_seed(8));
        assert_eq!(contender_seat(6), PlayerId::FIRST);
        assert_eq!(contender_seat(7), PlayerId::SECOND);
    }

    #[test]
    fn margin_shrinks_with_more_games() {
        let few = MatchResult {
            contender_wins: 6,
            opponent_wins: 4,
            draws: 0,
        };
        let many = MatchResult {
            contender_wins: 60,
            opponent_wins: 40,
            draws: 0,
        };

        assert!(many.score_margin() < few.score_margin());
        assert!((many.score_margin() - 1.96 * (0.24_f64 / 100.0).sqrt()).abs() < 1e-9);
    }

    #[test]
    fn game_between_random_agents_ends() {
        let game = play_game(&mut [random(1), random(2)], 3);

        assert!(game.outcome().is_some());
    }

    #[test]
    fn four_seat_game_deals_four_boards() {
        let game = play_game(&mut [random(1), random(2), random(3), random(4)], 5);

        assert_eq!(game.player_count(), 4);
        assert!(game.outcome().is_some());
    }

    #[test]
    fn three_player_match_plays_every_game() {
        let result = play_table_match(random, random, 3, 7, 2);

        assert_eq!(result.games(), 7);
    }

    #[test]
    fn network_plays_a_four_player_match() {
        let network = AzulNet::new(
            ModelConfig {
                width: 32,
                layers: 1,
                heads: 4,
                dropout: 0.0,
            },
            &default_device(),
        );
        let network = PreparedAgent::Puct {
            iterations: 4,
            evaluator: Box::new(NetworkEvaluator::new(network, default_device())),
        };

        let result = play_table_match(|seed| network.build(seed), random, 4, 4, 2);

        assert_eq!(result.games(), 4);
    }

    #[test]
    fn games_of_a_run_share_their_deal_and_rotate_the_contender() {
        let seats: Vec<_> = (6..9).map(|game| seating(game, 3)).collect();

        assert_eq!(
            seats,
            [0, 1, 2].map(|seat| (2, PlayerId::new(seat).expect("valid seat")))
        );
        assert_ne!(seating(9, 3).0, 2);
    }
}
