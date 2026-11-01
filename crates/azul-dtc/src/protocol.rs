//! The text the runner of the Digital Tabletop Competition exchanges with a
//! bot that asked for `both` forms of input, turned into games and back.
//!
//! The runner's colors `g o b y r` sit on the wall as the engine's colors in
//! `Color::ALL` order do, so the one maps to the other by index.

use anyhow::{Context, Result, bail};
use azul_engine::{Color, Destination, Game, Move, Source};
use serde_json::{Value, json};

/// The first line a bot writes: updates since its last turn, then the state.
pub const INPUT_FORM: &str = "both";

const COLOR_CHARS: [char; Color::COUNT] = ['g', 'o', 'b', 'y', 'r'];
const TILES_PER_COLOR: u8 = 20;
const FACTORIES: usize = 5;
const SIDE: usize = 5;
const EMPTY: [u8; Color::COUNT] = [0; Color::COUNT];
/// Index of the floor line among the destinations of the runner's moves.
const FLOOR: usize = 5;

/// What the runner sends at the start of one of the bot's turns.
#[derive(Debug)]
pub struct Turn {
    /// Computation time left for the rest of the match.
    pub remaining_ms: u64,
    /// Restocks among the updates, hence rounds begun since the last turn.
    pub restocks: u8,
    /// The state, the bot to move.
    pub state: State,
}

/// The runner's state, everything visible on the table.
#[derive(Debug)]
pub struct State {
    /// Center first, then the factories: tiles of each color.
    displays: [[u8; Color::COUNT]; FACTORIES + 1],
    token_in_center: bool,
    /// The bot, then its opponent.
    boards: [Board; 2],
    /// Board holding the first player token, if taken.
    token_holder: Option<usize>,
}

#[derive(Debug, Default)]
struct Board {
    /// Tiles of each pattern line and their color.
    pattern_lines: [(u8, Option<usize>); SIDE],
    /// Colors on the wall, by row and column.
    wall: [[Option<usize>; SIDE]; SIDE],
    /// Slots taken on the floor line, the first player token included.
    floor: u8,
    score: u16,
}

/// Reads one turn from `lines`.
///
/// # Errors
///
/// Fails when the lines do not follow the protocol.
pub fn read_turn(lines: &mut impl Iterator<Item = String>) -> Result<Turn> {
    let mut next = || lines.next().context("input ended mid-turn");
    let remaining_ms = next()?.trim().parse().context("remaining time")?;
    let updates: usize = next()?.trim().parse().context("update count")?;
    let mut restocks = 0;
    for _ in 0..updates {
        match next()?.trim() {
            "restock" => {
                restocks += 1;
                for _ in 0..FACTORIES {
                    next()?;
                }
            }
            "move" => {
                next()?;
            }
            other => bail!("unknown update {other:?}"),
        }
    }
    let state = read_state(&mut next)?;
    Ok(Turn {
        remaining_ms,
        restocks,
        state,
    })
}

fn read_state(next: &mut impl FnMut() -> Result<String>) -> Result<State> {
    let center = numbers(&next()?)?;
    let [green, orange, blue, yellow, red, token] = center[..] else {
        bail!("the center takes six numbers");
    };
    let mut displays = [[green, orange, blue, yellow, red]; FACTORIES + 1];
    for factory in &mut displays[1..] {
        *factory = numbers(&next()?)?
            .try_into()
            .ok()
            .context("a factory takes five numbers")?;
    }
    let token_holder = match next()?.trim() {
        "you" => Some(0),
        "opponent" => Some(1),
        "none" => None,
        other => bail!("unknown token holder {other:?}"),
    };
    let boards = [read_board(next)?, read_board(next)?];
    Ok(State {
        displays,
        token_in_center: token == 1,
        boards,
        token_holder,
    })
}

fn read_board(next: &mut impl FnMut() -> Result<String>) -> Result<Board> {
    let mut board = Board::default();
    for line in &mut board.pattern_lines {
        let text = next()?;
        let (count, color) = text.trim().split_once(' ').context("pattern line")?;
        *line = (
            count.parse().context("pattern line count")?,
            color_of(color)?,
        );
    }
    for row in &mut board.wall {
        let text = next()?;
        let cells: Vec<_> = text
            .split_whitespace()
            .map(color_of)
            .collect::<Result<_>>()?;
        *row = cells
            .try_into()
            .ok()
            .context("a wall row takes five cells")?;
    }
    let text = next()?;
    let [floor, score] = numbers(&text)?[..] else {
        bail!("floor and score take two numbers");
    };
    board.floor = floor;
    board.score = score.into();
    Ok(board)
}

fn numbers(line: &str) -> Result<Vec<u8>> {
    line.split_whitespace()
        .map(|number| number.parse().context("a number"))
        .collect()
}

/// `None` for an empty cell.
fn color_of(text: &str) -> Result<Option<usize>> {
    if text == "." {
        return Ok(None);
    }
    let mut chars = text.chars();
    let (Some(letter), None) = (chars.next(), chars.next()) else {
        bail!("unknown color {text:?}");
    };
    COLOR_CHARS
        .iter()
        .position(|&known| known == letter)
        .map(Some)
        .with_context(|| format!("unknown color {text:?}"))
}

impl State {
    /// The two-player game of this state at `round`, the bot moving at
    /// seat 0. The runner returns every discarded tile to the bag, so the
    /// tiles nowhere in sight are in the bag and the lid is empty; the
    /// floor line shows no colors, so its tiles are taken from the colors
    /// most missing.
    ///
    /// # Errors
    ///
    /// Fails when the state holds more tiles than the game.
    pub fn game(&self, round: u8) -> Result<Game> {
        let mut unseen = [TILES_PER_COLOR; Color::COUNT];

        for display in &self.displays {
            for (color, &count) in display.iter().enumerate() {
                take(&mut unseen, color, count)?;
            }
        }
        for board in &self.boards {
            for &(count, color) in &board.pattern_lines {
                if let Some(color) = color {
                    take(&mut unseen, color, count)?;
                }
            }
            for &color in board.wall.iter().flatten().flatten() {
                take(&mut unseen, color, 1)?;
            }
        }
        let mut boards: Vec<Value> = Vec::new();
        for (seat, board) in self.boards.iter().enumerate() {
            let holds_token = self.token_holder == Some(seat);
            let mut floor = [0; Color::COUNT];
            for _ in 0..board.floor.saturating_sub(u8::from(holds_token)) {
                let color = (0..Color::COUNT)
                    .max_by_key(|&color| unseen[color])
                    .expect("five colors");
                take(&mut unseen, color, 1)?;
                floor[color] += 1;
            }
            boards.push(board_json(board, floor, holds_token));
        }
        boards.resize(
            azul_engine::MAX_PLAYER_COUNT,
            board_json(&Board::default(), EMPTY, false),
        );
        let mut factories = vec![[0; Color::COUNT]; azul_engine::MAX_FACTORY_COUNT];
        factories[..FACTORIES].copy_from_slice(&self.displays[1..]);
        let first = self.token_holder.unwrap_or(0);
        let game = json!({
            "boards": boards,
            "player_count": 2,
            "table": {
                "factories": factories,
                "factory_count": FACTORIES,
                "center": self.displays[0],
                "has_first_player_token": self.token_in_center,
            },
            "supply": { "bag": unseen, "lid": EMPTY },
            "current_player": 0,
            "next_round_first_player": first,
            "round": round.max(1),
            "outcome": null,
        });
        serde_json::from_value(game).context("state is not a game")
    }
}

/// Removes `count` tiles of `color` from `unseen`.
fn take(unseen: &mut [u8; Color::COUNT], color: usize, count: u8) -> Result<()> {
    unseen[color] = unseen[color]
        .checked_sub(count)
        .with_context(|| format!("more than {TILES_PER_COLOR} tiles of a color"))?;
    Ok(())
}

fn board_json(board: &Board, floor: [u8; Color::COUNT], holds_token: bool) -> Value {
    let pattern_lines: Vec<Value> = board
        .pattern_lines
        .iter()
        .map(|&(count, color)| match color {
            Some(color) if count > 0 => {
                json!({ "Filling": { "color": color_name(color), "count": count } })
            }
            _ => json!("Empty"),
        })
        .collect();
    let mut wall = 0_u32;
    for (row, cells) in board.wall.iter().enumerate() {
        for (column, cell) in cells.iter().enumerate() {
            if cell.is_some() {
                wall |= 1 << (row * SIDE + column);
            }
        }
    }
    json!({
        "pattern_lines": pattern_lines,
        "wall": wall,
        "floor": { "tiles": floor, "has_first_player_token": holds_token },
        "score": board.score,
    })
}

fn color_name(color: usize) -> String {
    format!("{:?}", Color::ALL[color])
}

/// The runner's `d c l` for `chosen`.
#[must_use]
pub fn format_move(chosen: Move) -> String {
    let display = match chosen.source {
        Source::Center => 0,
        Source::Factory(factory) => factory.index() + 1,
    };
    let line = match chosen.destination {
        Destination::PatternLine(row) => row.index(),
        Destination::Floor => FLOOR,
    };
    format!("{display} {} {line}", COLOR_CHARS[chosen.color.index()])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The example of the I/O specification.
    const EXAMPLE: &str = "28220
1
move
0 g 0
0 0 1 1 0 0
0 0 0 0 0
0 1 1 1 1
1 1 1 0 1
0 1 1 1 1
0 0 0 0 0
opponent
0 .
2 r
0 .
2 b
3 g
. . b y .
. . o b .
. . . o b
. . . . .
. . . . .
0 7
1 g
0 .
2 g
3 y
3 y
. o . . .
. g o . .
y . . . .
. . r . .
. . . . .
1 6";

    fn example() -> Turn {
        read_turn(&mut EXAMPLE.lines().map(str::to_owned))
            .expect("the example follows the protocol")
    }

    #[test]
    fn example_reads_as_a_turn() {
        let turn = example();

        assert_eq!(turn.remaining_ms, 28_220);
        assert_eq!(turn.restocks, 0);
        assert_eq!(turn.state.token_holder, Some(1));
        assert_eq!(turn.state.boards[0].score, 7);
        assert_eq!(turn.state.boards[1].wall[2][0], Some(3));
    }

    #[test]
    fn example_is_a_game_of_the_bot_to_move() {
        let game = example().state.game(2).expect("a valid state");

        assert_eq!(game.current_player().index(), 0);
        assert_eq!(game.round(), 2);
        assert!(!game.is_first_player_token_in_center());
        assert_eq!(game.board(azul_engine::PlayerId::FIRST).score().value(), 7);
    }

    #[test]
    fn moves_of_the_example_are_those_of_the_runner() {
        let game = example().state.game(2).expect("a valid state");

        let moves: Vec<_> = game.legal_moves().into_iter().map(format_move).collect();

        assert!(moves.contains(&"0 b 5".to_owned()));
        assert!(moves.contains(&"3 g 0".to_owned()));
        // Blue already sits in the top row of the wall.
        assert!(!moves.contains(&"0 b 0".to_owned()));
    }
}
