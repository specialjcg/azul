//! `azul-stats <games> <iterations> <model> [--half] [--concurrent N] [--first-game N]`
//!
//! Self-play of one network against itself, two players, many games at once.
//! Writes one JSON line per game on stdout: every move with what it did to
//! the board, every round with each player's score and floor penalty, and
//! each player's wall at the end. Meant for studying what the network does,
//! not for rating it.

use anyhow::{Context, Result, bail};
use azul_arena::{AgentSpec, PreparedAgent, deal_seed};
use azul_engine::board::Wall;
use azul_engine::{Color, Destination, Game, Move, PlayerId, Row, Source};
use azul_mcts::{LeafRequest, SearchConfig, SearchSession};
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::SeedableRng;
use serde_json::{Value, json};

const USAGE: &str =
    "usage: azul-stats <games> <iterations> <model> [--half] [--concurrent N] [--first-game N]";

/// Floor penalties by slot.
const FLOOR_PENALTIES: [u16; 7] = [1, 1, 2, 2, 2, 3, 3];

fn main() -> Result<()> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [games, iterations, model, options @ ..] = arguments.as_slice() else {
        bail!(USAGE);
    };
    let games: u64 = games.parse().context(USAGE)?;
    let iterations: u32 = iterations.parse().context(USAGE)?;
    let (mut half, mut concurrency, mut first_game) = (false, 200_usize, 0_u64);
    let mut options = options.iter();
    while let Some(option) = options.next() {
        let mut value = || options.next().context(USAGE);
        match option.as_str() {
            "--half" => half = true,
            "--concurrent" => concurrency = value()?.parse()?,
            "--first-game" => first_game = value()?.parse()?,
            _ => bail!(USAGE),
        }
    }
    let PreparedAgent::Puct { evaluator, .. } = format!("puct:{iterations}:{model}")
        .parse::<AgentSpec>()?
        .prepare()?
    else {
        bail!("not a network agent");
    };
    let network = if half {
        evaluator.half_precision()
    } else {
        *evaluator
    };
    let config = SearchConfig::puct(iterations);

    let mut numbers = first_game..first_game + games;
    let mut running: Vec<Recorded> = numbers
        .by_ref()
        .take(concurrency)
        .map(Recorded::new)
        .collect();
    let mut batch: Vec<LeafRequest> = Vec::with_capacity(concurrency);
    let mut done = 0;
    loop {
        batch.clear();
        let mut index = 0;
        while index < running.len() {
            if let Some(request) = running[index].request(config) {
                batch.push(request);
                index += 1;
                continue;
            }
            println!("{}", running.swap_remove(index).summary());
            done += 1;
            if done % 50 == 0 {
                eprintln!("{done} games");
            }
            running.extend(numbers.next().map(Recorded::new));
        }
        if running.is_empty() {
            return Ok(());
        }
        let answers = network.evaluate_batch(&batch);
        for (game, answer) in running.iter_mut().zip(&answers) {
            game.search
                .as_mut()
                .expect("a leaf was requested")
                .resolve(answer);
        }
    }
}

/// One game played leaf by leaf, recording what happens.
struct Recorded {
    number: u64,
    game: Game,
    rngs: [Option<ChaCha8Rng>; 2],
    search: Option<SearchSession>,
    moves: Vec<Value>,
    rounds: Vec<Value>,
}

impl Recorded {
    fn new(number: u64) -> Self {
        let rng = |seat: u64| Some(ChaCha8Rng::seed_from_u64(number * 2 + seat + (1 << 40)));
        Self {
            number,
            // Games 2k and 2k + 1 share a deal; self-play needs only one of them.
            game: Game::with_players(2, deal_seed(number * 2)).expect("two players"),
            rngs: [rng(0), rng(1)],
            search: None,
            moves: Vec::new(),
            rounds: Vec::new(),
        }
    }

    /// Next leaf to evaluate, playing every finished search; `None` once
    /// the game is over.
    fn request(&mut self, config: SearchConfig) -> Option<LeafRequest> {
        loop {
            self.game.outcome().is_none().then_some(())?;
            let seat = self.game.current_player().index();
            let session = self.search.get_or_insert_with(|| {
                let rng = self.rngs[seat].take().expect("seat is not searching");
                SearchSession::new(config, self.game.clone(), rng)
            });
            if let Some(request) = session.request() {
                return Some(request);
            }
            let session = self.search.take().expect("a search is running");
            let report = session.report();
            let chosen = report.best_move().expect("game is not over");
            let value = report.value();
            self.rngs[seat] = Some(session.into_rng());
            self.play(chosen, value);
        }
    }

    fn play(&mut self, chosen: Move, value: f64) {
        let before = self.game.clone();
        let mover = before.current_player();
        let taken = before.tiles(chosen.source).count(chosen.color);
        let token = chosen.source == Source::Center && before.is_first_player_token_in_center();
        let board = before.board(mover);
        let (row, overflow) = match chosen.destination {
            Destination::Floor => (None, taken),
            Destination::PatternLine(row) => {
                let filled = board
                    .pattern_lines()
                    .content(row)
                    .map_or(0, |(_, count)| count);
                (
                    Some(row.index()),
                    taken.saturating_sub(row.capacity() - filled),
                )
            }
        };
        let completes = row.is_some() && overflow == 0 && {
            let line = Row::new(u8::try_from(row.unwrap_or(0)).unwrap_or(0)).expect("row");
            let filled = board
                .pattern_lines()
                .content(line)
                .map_or(0, |(_, count)| count);
            filled + taken >= line.capacity()
        };
        let legal = before.legal_moves().len();
        self.game.play(chosen).expect("search returns legal moves");
        self.moves.push(json!({
            "r": before.round(),
            "p": mover.index(),
            "src": match chosen.source { Source::Center => -1, Source::Factory(f) => i64::try_from(f.index()).unwrap_or(0) },
            "c": chosen.color.index(),
            "n": taken,
            "row": row,
            "of": overflow,
            "tok": token,
            "full": completes,
            "legal": legal,
            "v": (value * 1000.0).round() / 1000.0,
        }));
        if self.game.round() != before.round() || self.game.outcome().is_some() {
            self.rounds
                .push(round_summary(&before, &self.game, mover, overflow, token));
        }
    }

    fn summary(&self) -> String {
        let players: Vec<Value> = [PlayerId::FIRST, PlayerId::SECOND]
            .into_iter()
            .map(|player| {
                let board = self.game.board(player);
                let wall = board.wall();
                json!({
                    "score": board.score().value(),
                    "bonus": wall.end_bonus(),
                    "rows": wall.complete_row_count(),
                    "cols": complete_columns(wall),
                    "colors": complete_colors(wall),
                    "tiles": Row::ALL.iter().map(|&r| Color::ALL.iter().filter(|&&c| wall.has_color(r, c)).count()).sum::<usize>(),
                    "center_cols": Row::ALL.iter().map(|&r| Color::ALL.iter().filter(|&&c| wall.has_color(r, c) && (1..=3).contains(&Wall::column_of(r, c))).count()).sum::<usize>(),
                })
            })
            .collect();
        json!({
            "game": self.number,
            "players": players,
            "rounds": self.rounds,
            "moves": self.moves,
        })
        .to_string()
    }
}

/// Each player's score before and after the round that `last` move ends,
/// and the floor penalty that round cost before any clamping at zero.
fn round_summary(before: &Game, after: &Game, mover: PlayerId, overflow: u8, token: bool) -> Value {
    let players: Vec<Value> = [PlayerId::FIRST, PlayerId::SECOND]
        .into_iter()
        .map(|player| {
            let board = before.board(player);
            let floor = board.floor();
            let mut slots =
                usize::from(floor.tiles().total()) + usize::from(floor.has_first_player_token());
            if player == mover {
                slots += usize::from(overflow) + usize::from(token);
            }
            let penalty: u16 = FLOOR_PENALTIES.iter().take(slots).sum();
            json!({
                "before": board.score().value(),
                "after": after.board(player).score().value(),
                "floor": penalty,
                "first_next": after.outcome().is_none() && after.current_player() == player,
            })
        })
        .collect();
    json!({ "r": before.round(), "players": players })
}

fn complete_columns(wall: &Wall) -> usize {
    (0..5)
        .filter(|&column| {
            Row::ALL.iter().all(|&row| {
                Color::ALL.iter().any(|&color| {
                    Wall::column_of(row, color) == column && wall.has_color(row, color)
                })
            })
        })
        .count()
}

fn complete_colors(wall: &Wall) -> usize {
    Color::ALL
        .iter()
        .filter(|&&color| Row::ALL.iter().all(|&row| wall.has_color(row, color)))
        .count()
}
