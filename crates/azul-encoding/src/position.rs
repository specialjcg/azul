use azul_engine::board::PlayerBoard;
use azul_engine::{Color, FactoryId, Game, Row, Source, TileCounts};

/// Tokens per position: 5 factories, center, 7 per player, one global.
pub const TOKEN_COUNT: usize = 21;
/// Features per token; unused trailing features are zero.
pub const FEATURE_COUNT: usize = 12;
/// Distinct token roles; the five factories share one role.
pub const TOKEN_TYPE_COUNT: usize = 17;

/// Role of each token, for a learned type embedding. Factories share role 0
/// so the model cannot depend on factory order.
pub const TOKEN_TYPES: [u8; TOKEN_COUNT] = [
    0, 0, 0, 0, 0, // factories
    1, // center
    2, 3, 4, 5, 6, 7, 8, // me: five pattern lines, floor, score
    9, 10, 11, 12, 13, 14, 15, // opponent: same layout
    16, // global
];

const FACTORY_SCALE: f32 = 4.0;
const CENTER_SCALE: f32 = 10.0;
const LARGEST_LINE: f32 = 5.0;
const LARGEST_FLOOR_PENALTY: f32 = 14.0;
const SCORE_SCALE: f32 = 100.0;
const ROUND_SCALE: f32 = 10.0;
const BOARD_TOKENS: usize = 7;
const MY_BOARD_START: usize = 6;
const OPPONENT_BOARD_START: usize = MY_BOARD_START + BOARD_TOKENS;
const CENTER_TOKEN: usize = 5;
const GLOBAL_TOKEN: usize = TOKEN_COUNT - 1;

// Feature columns of a pattern line token, after the five color flags.
const LINE_FILL: usize = Color::COUNT;
const LINE_FREE: usize = LINE_FILL + 1;
const LINE_WALL_COLORS: usize = LINE_FREE + 1;

type Token = [f32; FEATURE_COUNT];

/// An encoded position.
#[derive(Debug, Clone, PartialEq)]
pub struct Position {
    /// One feature row per token, in [`TOKEN_TYPES`] order.
    pub tokens: [[f32; FEATURE_COUNT]; TOKEN_COUNT],
}

/// Encodes `game` from the point of view of the player to move.
#[must_use]
pub fn encode(game: &Game) -> Position {
    let me = game.current_player();
    let mut tokens = [[0.0; FEATURE_COUNT]; TOKEN_COUNT];
    for (token, factory_id) in tokens.iter_mut().zip(FactoryId::ALL) {
        *token = tile_token(game.tiles(Source::Factory(factory_id)), FACTORY_SCALE);
    }
    tokens[CENTER_TOKEN] = tile_token(game.tiles(Source::Center), CENTER_SCALE);
    tokens[CENTER_TOKEN][Color::COUNT] =
        f32::from(u8::from(game.is_first_player_token_in_center()));
    let boards = [(MY_BOARD_START, me), (OPPONENT_BOARD_START, me.opponent())];
    for (start, player) in boards {
        tokens[start..start + BOARD_TOKENS].copy_from_slice(&board_tokens(game.board(player)));
    }
    tokens[GLOBAL_TOKEN][0] = f32::from(game.round()) / ROUND_SCALE;
    Position { tokens }
}

fn tile_token(tiles: &TileCounts, scale: f32) -> Token {
    let mut token = [0.0; FEATURE_COUNT];
    for color in Color::ALL {
        token[color.index()] = f32::from(tiles.count(color)) / scale;
    }
    token
}

/// Five pattern lines, then floor, then score.
fn board_tokens(board: &PlayerBoard) -> [Token; BOARD_TOKENS] {
    let mut tokens = [[0.0; FEATURE_COUNT]; BOARD_TOKENS];
    for (token, row) in tokens.iter_mut().zip(Row::ALL) {
        *token = line_token(board, row);
    }
    let floor = &mut tokens[Row::ALL.len()];
    floor[0] = f32::from(board.floor().penalty()) / LARGEST_FLOOR_PENALTY;
    floor[1] = f32::from(u8::from(board.floor().has_first_player_token()));
    let score = &mut tokens[Row::ALL.len() + 1];
    score[0] = f32::from(board.score().value()) / SCORE_SCALE;
    score[1] = f32::from(board.wall().end_bonus()) / SCORE_SCALE;
    score[2] = board.wall().complete_row_count() as f32 / LARGEST_LINE;
    tokens
}

/// Line color flags, fill ratio, free slots, and which colors its wall row holds.
fn line_token(board: &PlayerBoard, row: Row) -> Token {
    let mut token = [0.0; FEATURE_COUNT];
    let filled = match board.pattern_lines().content(row) {
        Some((color, count)) => {
            token[color.index()] = 1.0;
            count
        }
        None => 0,
    };
    token[LINE_FILL] = f32::from(filled) / f32::from(row.capacity());
    token[LINE_FREE] = f32::from(row.capacity() - filled) / LARGEST_LINE;
    for color in Color::ALL {
        let is_on_wall = board.wall().has_color(row, color);
        token[LINE_WALL_COLORS + color.index()] = f32::from(u8::from(is_on_wall));
    }
    token
}

#[cfg(test)]
mod tests {
    use azul_engine::{Destination, Move};

    use super::*;

    const FIRST_FACTORY_TOKEN: usize = 0;
    const MY_FIRST_LINE_TOKEN: usize = 6;
    const OPPONENT_FIRST_LINE_TOKEN: usize = 13;

    fn row(index: u8) -> Row {
        Row::new(index).expect("test row index is valid")
    }

    #[test]
    fn factory_token_holds_tile_counts_per_color() {
        let game = Game::new(1);
        let factory = game.tiles(Source::Factory(FactoryId::ALL[0]));

        let position = encode(&game);

        for color in Color::ALL {
            let expected = f32::from(factory.count(color)) / 4.0;
            assert_eq!(
                position.tokens[FIRST_FACTORY_TOKEN][color.index()],
                expected
            );
        }
    }

    #[test]
    fn center_token_flags_the_first_player_token() {
        let position = encode(&Game::new(2));

        assert_eq!(position.tokens[CENTER_TOKEN][Color::COUNT], 1.0);
    }

    #[test]
    fn opponent_tokens_show_the_move_just_played() {
        let mut game = Game::new(3);
        let source = Source::Factory(FactoryId::ALL[0]);
        let color = game.tiles(source).colors().next().expect("factory is full");
        game.play(Move {
            source,
            color,
            destination: Destination::PatternLine(row(4)),
        })
        .expect("empty line takes any color");

        let position = encode(&game);

        let opponent_last_line = position.tokens[OPPONENT_FIRST_LINE_TOKEN + 4];
        let my_last_line = position.tokens[MY_FIRST_LINE_TOKEN + 4];
        assert_eq!(opponent_last_line[color.index()], 1.0);
        assert!(my_last_line[..Color::COUNT].iter().all(|&flag| flag == 0.0));
    }

    #[test]
    fn global_token_holds_the_round() {
        let position = encode(&Game::new(4));

        assert!(position.tokens[GLOBAL_TOKEN][0] > 0.0);
    }

    #[test]
    fn token_types_cover_every_role() {
        let highest = TOKEN_TYPES.iter().copied().max().expect("tokens exist");

        assert_eq!(usize::from(highest) + 1, TOKEN_TYPE_COUNT);
    }
}
