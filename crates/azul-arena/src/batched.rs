//! Matches between two searches over many games at once: the pending
//! leaves of each side are evaluated together, one batch per side.

use std::collections::HashMap;

use azul_engine::{Game, PlayerId};
use azul_mcts::{Evaluation, LeafRequest, SearchConfig, SearchSession};
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;

use crate::{GameResult, MatchResult, OPPONENT_SEED_OFFSET, contender_seat, deal_seed};

/// Settings of [`play_batched_match`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BatchedConfig {
    /// Search of the contender before each of its moves.
    pub contender: SearchConfig,
    /// Search of the opponent before each of its moves.
    pub opponent: SearchConfig,
    /// Games in progress at once, hence the largest batch per side.
    pub concurrency: usize,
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

/// Plays up to `games` games, `config.concurrency` at a time, seats and
/// deals as in [`crate::play_match`], whose result it reproduces. The
/// leaves of each side go to `evaluate` together, which must answer them in
/// order. After each finished pair of games, `stop` sees the result so far
/// and may end the match.
pub fn play_batched_match(
    config: BatchedConfig,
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
    let mut tally = PairTally::new(games);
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

/// Results counted pair by pair, so that a stopped match never holds a
/// game whose twin, dealt alike, is missing.
struct PairTally {
    games: u64,
    unpaired: HashMap<u64, GameResult>,
    result: MatchResult,
}

impl PairTally {
    fn new(games: u64) -> Self {
        Self {
            games,
            unpaired: HashMap::new(),
            result: MatchResult::default(),
        }
    }

    /// Adds game `index`; true when the result changed.
    fn add(&mut self, index: u64, game: GameResult) -> bool {
        let twin = index ^ 1;
        if twin >= self.games {
            self.result.record(game);
            return true;
        }
        let Some(twin_game) = self.unpaired.remove(&twin) else {
            self.unpaired.insert(index, game);
            return false;
        };
        self.result.record(game);
        self.result.record(twin_game);
        true
    }
}

/// One game driven leaf by leaf, each side searching with its own
/// randomness as a [`azul_mcts::MctsAgent`] built from the game's seed would.
struct ArenaGame {
    index: u64,
    game: Game,
    contender_seat: PlayerId,
    searches: [SearchConfig; 2],
    /// Randomness of each side between its searches.
    rngs: [Option<ChaCha8Rng>; 2],
    /// Search of the side to move, once started.
    search: Option<(Side, SearchSession)>,
}

impl ArenaGame {
    fn new(config: &BatchedConfig, index: u64) -> Self {
        Self {
            index,
            game: Game::new(deal_seed(index)),
            contender_seat: contender_seat(index),
            searches: [config.contender, config.opponent],
            rngs: [
                Some(ChaCha8Rng::seed_from_u64(index)),
                Some(ChaCha8Rng::seed_from_u64(index + OPPONENT_SEED_OFFSET)),
            ],
            search: None,
        }
    }

    /// Next leaf to evaluate and whose it is, playing every move whose
    /// search is complete; `None` once the game is over.
    fn request(&mut self) -> Option<(Side, LeafRequest)> {
        loop {
            self.game.outcome().is_none().then_some(())?;
            if self.search.is_none() {
                let side = self.side_to_move();
                let rng = self.rngs[side.index()]
                    .take()
                    .expect("side is not searching");
                let session =
                    SearchSession::new(self.searches[side.index()], self.game.clone(), rng);
                self.search = Some((side, session));
            }
            let (side, session) = self.search.as_mut().expect("a search is running");
            if let Some(request) = session.request() {
                return Some((*side, request));
            }
            self.play_searched_move();
        }
    }

    /// Answers the last request.
    fn resolve(&mut self, evaluation: &Evaluation) {
        let (_, session) = self.search.as_mut().expect("a leaf was requested");
        session.resolve(evaluation);
    }

    fn side_to_move(&self) -> Side {
        if self.game.current_player() == self.contender_seat {
            Side::Contender
        } else {
            Side::Opponent
        }
    }

    /// Plays the most visited move of the finished search.
    fn play_searched_move(&mut self) {
        let (side, session) = self.search.take().expect("a search is running");
        let chosen = session.report().best_move().expect("game is not over");
        self.rngs[side.index()] = Some(session.into_rng());
        self.game.play(chosen).expect("search returns legal moves");
    }

    fn result(&self) -> GameResult {
        let outcome = self.game.outcome().expect("game is over");
        GameResult::new(outcome, self.contender_seat)
    }
}

#[cfg(test)]
mod tests {
    use azul_engine::Move;
    use azul_mcts::{Agent, Evaluator, Mcts, MctsAgent, Selection, heuristic};

    use super::*;
    use crate::play_match;

    const SEARCH: SearchConfig = SearchConfig {
        iterations: 12,
        exploration: 1.5,
        selection: Selection::Puct,
        root_noise: None,
    };

    /// Weaker on purpose, so that the sides differ.
    const SHALLOW: SearchConfig = SearchConfig {
        iterations: 3,
        ..SEARCH
    };

    const CONFIG: BatchedConfig = BatchedConfig {
        contender: SEARCH,
        opponent: SHALLOW,
        concurrency: 3,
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
    fn stopping_keeps_whole_pairs() {
        let result = play_batched_match(
            CONFIG,
            20,
            |_, requests| judge_batch(requests),
            |result| result.games() >= 4,
        );

        assert_eq!(result.games(), 4);
    }

    #[test]
    fn unpaired_last_game_counts() {
        let mut tally = PairTally::new(3);

        assert!(!tally.add(1, GameResult::Win));
        assert!(tally.add(2, GameResult::Loss));
        assert!(tally.add(0, GameResult::Draw));
        assert_eq!(tally.result.games(), 3);
    }
}
