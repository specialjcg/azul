//! Matches over many games at once: the pending leaves of each searching
//! side are evaluated together, one batch per side.

use std::collections::HashMap;

use azul_engine::{Game, PlayerId};
use azul_mcts::{Agent, Evaluation, LeafRequest, SearchConfig, SearchSession};
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;

use crate::{GameResult, MatchResult, OPPONENT_SEED_OFFSET, OPPONENT_SEED_STRIDE, seating};

/// How one side picks its moves.
#[derive(Clone, Copy)]
pub enum Player<'a> {
    /// A search whose leaves go to the match's evaluation callback.
    Search(SearchConfig),
    /// An agent that moves on its own, built from a seed.
    Agent(&'a dyn Fn(u64) -> Box<dyn Agent>),
}

/// Settings of [`play_batched_match`].
#[derive(Clone, Copy)]
pub struct BatchedConfig<'a> {
    /// The agent being tested.
    pub contender: Player<'a>,
    /// The agent of every other seat.
    pub opponent: Player<'a>,
    /// Players of a game, two to four.
    pub players: u8,
    /// Games in progress at once, hence the largest batch per side.
    pub concurrency: usize,
    /// Number of the first game, whose deal and seeds the match starts
    /// from: a multiple of `players`, so that runs stay dealt alike.
    pub first_game: u64,
}

/// One side of the match.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    /// The agent being tested.
    Contender,
    /// The reference agent.
    Opponent,
}

impl Side {
    const BOTH: [Self; 2] = [Self::Contender, Self::Opponent];

    const fn index(self) -> usize {
        match self {
            Self::Contender => 0,
            Self::Opponent => 1,
        }
    }
}

/// Plays up to `games` games, `config.concurrency` at a time, seats, deals
/// and seeds as in [`crate::play_table_match`], whose result it reproduces.
/// The leaves of each searching side go to `evaluate` together, which must
/// answer them in order. After each finished run of games dealt alike,
/// `stop` sees the result so far and may end the match.
///
/// # Panics
///
/// Panics unless `config.players` is two to four.
pub fn play_batched_match(
    config: BatchedConfig<'_>,
    games: u64,
    mut evaluate: impl FnMut(Side, &[LeafRequest]) -> Vec<Evaluation>,
    mut stop: impl FnMut(&MatchResult) -> bool,
) -> MatchResult {
    let mut seeds = 0..games;
    let mut running: Vec<ArenaGame> = seeds
        .by_ref()
        .take(config.concurrency)
        .map(|index| ArenaGame::new(&config, index))
        .collect();
    let mut tally = RunTally::new(games, config.players);
    let mut sides = Vec::with_capacity(config.concurrency);
    let mut batches: [Vec<LeafRequest>; 2] = Default::default();
    loop {
        sides.clear();
        batches.iter_mut().for_each(Vec::clear);
        let mut index = 0;
        while index < running.len() {
            if let Some((side, request)) = running[index].request() {
                sides.push(side);
                batches[side.index()].push(request);
                index += 1;
                continue;
            }
            let finished = running.swap_remove(index);
            if tally.add(finished.index, finished.result()) && stop(&tally.result) {
                return tally.result;
            }
            running.extend(seeds.next().map(|index| ArenaGame::new(&config, index)));
        }
        if running.is_empty() {
            return tally.result;
        }
        let mut answers = Side::BOTH.map(|side| {
            let batch = &batches[side.index()];
            let answers = if batch.is_empty() {
                Vec::new()
            } else {
                evaluate(side, batch)
            };
            answers.into_iter()
        });
        for (game, side) in running.iter_mut().zip(&sides) {
            let answer = answers[side.index()]
                .next()
                .expect("one evaluation per request");
            game.resolve(&answer);
        }
    }
}

/// Results counted run by run, so that a stopped match never holds a game
/// whose siblings, dealt alike, are missing.
struct RunTally {
    games: u64,
    players: u64,
    pending: HashMap<u64, Vec<GameResult>>,
    result: MatchResult,
}

impl RunTally {
    fn new(games: u64, players: u8) -> Self {
        Self {
            games,
            players: u64::from(players),
            pending: HashMap::new(),
            result: MatchResult::default(),
        }
    }

    /// Adds game `index`; true when the result changed.
    fn add(&mut self, index: u64, game: GameResult) -> bool {
        let first = index - index % self.players;
        let run_length = self.players.min(self.games - first);
        let run = self.pending.entry(first).or_default();
        run.push(game);
        if (run.len() as u64) < run_length {
            return false;
        }
        for game in self.pending.remove(&first).expect("run just filled") {
            self.result.record(game);
        }
        true
    }
}

/// How the player at one seat moves.
enum Seat {
    /// Searching, its randomness kept between searches.
    Searching {
        side: Side,
        config: SearchConfig,
        rng: Option<Box<ChaCha8Rng>>,
    },
    /// Moving on its own.
    Playing(Box<dyn Agent>),
}

impl Seat {
    fn new(side: Side, player: Player<'_>, seed: u64) -> Self {
        match player {
            Player::Search(config) => Self::Searching {
                side,
                config,
                rng: Some(Box::new(ChaCha8Rng::seed_from_u64(seed))),
            },
            Player::Agent(build) => Self::Playing(build(seed)),
        }
    }
}

/// One game driven leaf by leaf, each searching seat with its own
/// randomness as a [`azul_mcts::MctsAgent`] built from its seed would.
struct ArenaGame {
    index: u64,
    game: Game,
    contender_seat: PlayerId,
    seats: Vec<Seat>,
    /// Search of the seat to move, once started.
    search: Option<SearchSession>,
}

impl ArenaGame {
    fn new(config: &BatchedConfig<'_>, index: u64) -> Self {
        let number = config.first_game + index;
        let (deal, contender_seat) = seating(number, config.players);
        let mut opponent_seeds =
            (0..).map(|rank| number + rank * OPPONENT_SEED_STRIDE + OPPONENT_SEED_OFFSET);
        let seats = (0..config.players)
            .map(|seat| {
                if usize::from(seat) == contender_seat.index() {
                    Seat::new(Side::Contender, config.contender, number)
                } else {
                    let seed = opponent_seeds.next().expect("endless seeds");
                    Seat::new(Side::Opponent, config.opponent, seed)
                }
            })
            .collect();
        Self {
            index,
            game: Game::with_players(config.players, deal).expect("two to four players"),
            contender_seat,
            seats,
            search: None,
        }
    }

    /// Next leaf to evaluate and whose it is, playing every move whose
    /// search is complete and every move of a seat that does not search;
    /// `None` once the game is over.
    fn request(&mut self) -> Option<(Side, LeafRequest)> {
        loop {
            self.game.outcome().is_none().then_some(())?;
            match &mut self.seats[self.game.current_player().index()] {
                Seat::Playing(agent) => {
                    let chosen = agent.choose(&self.game).expect("game is not over");
                    self.game.play(chosen).expect("agents play legal moves");
                }
                Seat::Searching { side, config, rng } => {
                    let session = self.search.get_or_insert_with(|| {
                        let rng = rng.take().expect("seat is not searching");
                        SearchSession::new(*config, self.game.clone(), *rng)
                    });
                    if let Some(request) = session.request() {
                        return Some((*side, request));
                    }
                    self.play_searched_move();
                }
            }
        }
    }

    /// Answers the last request.
    fn resolve(&mut self, evaluation: &Evaluation) {
        let session = self.search.as_mut().expect("a leaf was requested");
        session.resolve(evaluation);
    }

    /// Plays the most visited move of the finished search.
    fn play_searched_move(&mut self) {
        let session = self.search.take().expect("a search is running");
        let chosen = session.report().best_move().expect("game is not over");
        if let Seat::Searching { rng, .. } = &mut self.seats[self.game.current_player().index()] {
            *rng = Some(Box::new(session.into_rng()));
        }
        self.game.play(chosen).expect("search returns legal moves");
    }

    fn result(&self) -> GameResult {
        GameResult::new(&self.game, self.contender_seat)
    }
}

#[cfg(test)]
mod tests {
    use azul_engine::Move;
    use azul_mcts::{Evaluator, Mcts, MctsAgent, heuristic};

    use super::*;
    use crate::{play_match, play_table_match};

    const SEARCH: SearchConfig = SearchConfig::puct(12);

    /// Weaker on purpose, so that the sides differ.
    const SHALLOW: SearchConfig = SearchConfig {
        iterations: 3,
        ..SEARCH
    };

    const CONFIG: BatchedConfig<'static> = BatchedConfig {
        contender: Player::Search(SEARCH),
        opponent: Player::Search(SHALLOW),
        players: 2,
        concurrency: 3,
        first_game: 0,
    };

    /// Deterministic leaf judge: heuristic value, uniform priors.
    #[derive(Debug, Clone, Copy)]
    struct Judge;

    impl Evaluator for Judge {
        fn evaluate(&mut self, game: Game, moves: &[Move]) -> Evaluation {
            let share = 1.0 / moves.len().max(1) as f32;
            Evaluation {
                value: heuristic::position_value(&game),
                priors: vec![share; moves.len()],
            }
        }
    }

    fn judge_batch(requests: &[LeafRequest]) -> Vec<Evaluation> {
        requests
            .iter()
            .map(|request| Judge.evaluate(request.game.clone(), &request.moves))
            .collect()
    }

    fn agent(config: SearchConfig, seed: u64) -> Box<dyn Agent> {
        Box::new(MctsAgent::new(Mcts::new(config, Judge, seed)))
    }

    #[test]
    fn batched_match_reproduces_the_threaded_one() {
        let batched = play_batched_match(CONFIG, 7, |_, requests| judge_batch(requests), |_| false);
        let threaded = play_match(
            |seed| agent(SEARCH, seed),
            |seed| agent(SHALLOW, seed + OPPONENT_SEED_OFFSET),
            7,
            2,
        );

        assert_eq!(batched, threaded);
    }

    #[test]
    fn batched_table_match_against_agents_reproduces_the_threaded_one() {
        let shallow = |seed| agent(SHALLOW, seed);
        let config = BatchedConfig {
            opponent: Player::Agent(&shallow),
            players: 3,
            ..CONFIG
        };

        let batched = play_batched_match(config, 7, |_, requests| judge_batch(requests), |_| false);
        let threaded = play_table_match(
            |seed| agent(SEARCH, seed),
            |seed| agent(SHALLOW, seed + OPPONENT_SEED_OFFSET),
            3,
            7,
            2,
        );

        assert_eq!(batched, threaded);
    }

    #[test]
    fn agents_that_do_not_search_send_no_leaves() {
        let shallow = |seed| agent(SHALLOW, seed);
        let config = BatchedConfig {
            opponent: Player::Agent(&shallow),
            players: 4,
            ..CONFIG
        };
        let mut sides = Vec::new();

        play_batched_match(
            config,
            4,
            |side, requests| {
                sides.push(side);
                judge_batch(requests)
            },
            |_| false,
        );

        assert!(sides.iter().all(|&side| side == Side::Contender));
    }

    #[test]
    fn batches_never_exceed_the_concurrency() {
        let mut largest = 0;
        play_batched_match(
            CONFIG,
            7,
            |_, requests| {
                largest = largest.max(requests.len());
                judge_batch(requests)
            },
            |_| false,
        );

        assert!((1..=CONFIG.concurrency).contains(&largest));
    }

    #[test]
    fn stopping_keeps_whole_runs() {
        let config = BatchedConfig {
            players: 3,
            ..CONFIG
        };

        let result = play_batched_match(
            config,
            20,
            |_, requests| judge_batch(requests),
            |result| result.games() >= 4,
        );

        assert_eq!(result.games(), 6);
    }

    #[test]
    fn short_last_run_counts() {
        let mut tally = RunTally::new(5, 3);

        assert!(!tally.add(1, GameResult::Win));
        assert!(!tally.add(3, GameResult::Loss));
        assert!(tally.add(4, GameResult::Draw));
        assert_eq!(tally.result.games(), 2);
    }
}
