use azul_engine::board::PlayerBoard;
use azul_engine::{
    Color, FactoryId, Game, MAX_FACTORY_COUNT, MAX_PLAYER_COUNT, PlayerId, Row, Source, TileCounts,
};

/// Tokens per position: 9 factories, center, 7 per seat, one global.
pub const TOKEN_COUNT: usize = MAX_FACTORY_COUNT + 1 + MAX_PLAYER_COUNT * BOARD_TOKENS + 1;
/// Features per token; unused trailing features are zero.
pub const FEATURE_COUNT: usize = 12;
/// Distinct token roles; the nine factories share one role.
pub const TOKEN_TYPE_COUNT: usize = 2 + MAX_PLAYER_COUNT * BOARD_TOKENS + 1;

/// Role of each token, for a learned type embedding. Factories share role 0
/// so the model cannot depend on factory order.
pub const TOKEN_TYPES: [u8; TOKEN_COUNT] = token_types();

const FACTORY_SCALE: f32 = 4.0;
const CENTER_SCALE: f32 = 10.0;
const LARGEST_LINE: f32 = 5.0;
const LARGEST_FLOOR_PENALTY: f32 = 14.0;
const SCORE_SCALE: f32 = 100.0;
const ROUND_SCALE: f32 = 10.0;
pub(crate) const BOARD_TOKENS: usize = 7;
pub(crate) const CENTER_TOKEN: usize = MAX_FACTORY_COUNT;
pub(crate) const FIRST_BOARD_TOKEN: usize = CENTER_TOKEN + 1;
/// Index of the global token, last of every position.
pub const GLOBAL_TOKEN: usize = TOKEN_COUNT - 1;
const FACTORY_ROLE: u8 = 0;
const CENTER_ROLE: u8 = 1;
const FIRST_BOARD_ROLE: u8 = 2;
/// First feature of the global token flagging the seats beyond the second:
/// the flag of seat `2 + k` is at `EXTRA_SEAT_FEATURE + k`. A two-player
/// position flags none, as the two-player encoding did.
pub const EXTRA_SEAT_FEATURE: usize = 1;
const FEWEST_PLAYERS: usize = 2;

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

impl Position {
    /// Number of players of the encoded game, read from the global token.
    #[must_use]
    pub fn player_count(&self) -> usize {
        let flags = &self.tokens[GLOBAL_TOKEN][EXTRA_SEAT_FEATURE..];
        FEWEST_PLAYERS
            + flags[..MAX_PLAYER_COUNT - FEWEST_PLAYERS]
                .iter()
                .filter(|&&flag| flag > 0.0)
                .count()
    }
}

/// For every token, whether it encodes something in a game of
/// `player_count` players: the factories in play, the center, the boards
/// of the seats in play and the global token.
#[must_use]
pub fn tokens_in_play(player_count: usize) -> [bool; TOKEN_COUNT] {
    let mut in_play = [false; TOKEN_COUNT];
    in_play[..2 * player_count + 1].fill(true);
    in_play[CENTER_TOKEN..FIRST_BOARD_TOKEN + player_count * BOARD_TOKENS].fill(true);
    in_play[GLOBAL_TOKEN] = true;
    in_play
}

/// Players of `game` in seat order: the player to move, then the others in
/// turn order. Encodings and value targets list seats in this order.
pub fn seats(game: &Game) -> impl Iterator<Item = PlayerId> + use<> {
    let count = game.player_count();
    let mover = game.current_player().index();
    (0..count).map(move |offset| {
        let index = u8::try_from((mover + offset) % count).expect("at most four players");
        PlayerId::new(index).expect("seat index is below the player count")
    })
}

/// Encodes `game` from the point of view of the player to move.
#[must_use]
pub fn encode(game: &Game) -> Position {
    let mut tokens = [[0.0; FEATURE_COUNT]; TOKEN_COUNT];
    for (token, factory_id) in tokens
        .iter_mut()
        .zip(FactoryId::ALL)
        .take(game.factory_count())
    {
        *token = tile_token(game.tiles(Source::Factory(factory_id)), FACTORY_SCALE);
    }
    tokens[CENTER_TOKEN] = tile_token(game.tiles(Source::Center), CENTER_SCALE);
    tokens[CENTER_TOKEN][Color::COUNT] =
        f32::from(u8::from(game.is_first_player_token_in_center()));
    for (seat, player) in seats(game).enumerate() {
        let start = FIRST_BOARD_TOKEN + seat * BOARD_TOKENS;
        tokens[start..start + BOARD_TOKENS].copy_from_slice(&board_tokens(game.board(player)));
    }
    tokens[GLOBAL_TOKEN][0] = f32::from(game.round()) / ROUND_SCALE;
    for seat in FEWEST_PLAYERS..game.player_count() {
        tokens[GLOBAL_TOKEN][EXTRA_SEAT_FEATURE + seat - FEWEST_PLAYERS] = 1.0;
    }
    Position { tokens }
}

const fn token_types() -> [u8; TOKEN_COUNT] {
    let mut types = [FACTORY_ROLE; TOKEN_COUNT];
    types[CENTER_TOKEN] = CENTER_ROLE;
    let mut board_token = 0;
    while board_token < MAX_PLAYER_COUNT * BOARD_TOKENS {
        types[FIRST_BOARD_TOKEN + board_token] = FIRST_BOARD_ROLE + board_token as u8;
        board_token += 1;
    }
    types[GLOBAL_TOKEN] = (TOKEN_TYPE_COUNT - 1) as u8;
    types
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
    const MY_FIRST_LINE_TOKEN: usize = FIRST_BOARD_TOKEN;
    const NEXT_FIRST_LINE_TOKEN: usize = FIRST_BOARD_TOKEN + BOARD_TOKENS;

    fn row(index: u8) -> Row {
        Row::new(index).expect("test row index is valid")
    }

    fn game_of(players: u8, seed: u64) -> Game {
        Game::with_players(players, seed).expect("two to four players")
    }

    fn take_first_factory_to_last_line(game: &mut Game) -> Color {
        let source = Source::Factory(FactoryId::ALL[0]);
        let color = game.tiles(source).colors().next().expect("factory is full");
        game.play(Move {
            source,
            color,
            destination: Destination::PatternLine(row(4)),
        })
        .expect("empty line takes any color");
        color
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
    fn factories_out_of_play_are_empty() {
        let position = encode(&Game::new(1));

        for token in &position.tokens[5..CENTER_TOKEN] {
            assert!(token.iter().all(|&feature| feature == 0.0));
        }
    }

    #[test]
    fn four_players_fill_every_factory() {
        let position = encode(&game_of(4, 1));

        for token in &position.tokens[..CENTER_TOKEN] {
            assert!(token.iter().sum::<f32>() > 0.0);
        }
    }

    #[test]
    fn center_token_flags_the_first_player_token() {
        let position = encode(&Game::new(2));

        assert_eq!(position.tokens[CENTER_TOKEN][Color::COUNT], 1.0);
    }

    #[test]
    fn the_player_who_just_moved_sits_last() {
        let mut game = game_of(3, 3);
        let color = take_first_factory_to_last_line(&mut game);

        let position = encode(&game);

        let last_seat_line = position.tokens[FIRST_BOARD_TOKEN + 2 * BOARD_TOKENS + 4];
        let my_last_line = position.tokens[MY_FIRST_LINE_TOKEN + 4];
        let next_last_line = position.tokens[NEXT_FIRST_LINE_TOKEN + 4];
        assert_eq!(last_seat_line[color.index()], 1.0);
        assert!(my_last_line[..Color::COUNT].iter().all(|&flag| flag == 0.0));
        assert!(
            next_last_line[..Color::COUNT]
                .iter()
                .all(|&flag| flag == 0.0)
        );
    }

    #[test]
    fn seats_start_with_the_mover() {
        let mut game = game_of(4, 5);
        take_first_factory_to_last_line(&mut game);

        let order: Vec<usize> = seats(&game).map(PlayerId::index).collect();

        assert_eq!(order, [1, 2, 3, 0]);
    }

    #[test]
    fn empty_seats_have_empty_boards() {
        let position = encode(&game_of(3, 4));

        let fourth_seat = FIRST_BOARD_TOKEN + 3 * BOARD_TOKENS;
        for token in &position.tokens[fourth_seat..GLOBAL_TOKEN] {
            assert!(token.iter().all(|&feature| feature == 0.0));
        }
    }

    #[test]
    fn global_token_holds_the_round_and_the_player_count() {
        for players in 2..=4 {
            let position = encode(&game_of(players, 4));

            assert!(position.tokens[GLOBAL_TOKEN][0] > 0.0);
            assert_eq!(position.player_count(), usize::from(players));
        }
    }

    #[test]
    fn tokens_in_play_match_the_tokens_encoded() {
        for players in 2..=4 {
            let game = game_of(players, 4);
            let position = encode(&game);
            let in_play = tokens_in_play(usize::from(players));

            assert_eq!(
                in_play.iter().filter(|&&token| token).count(),
                game.factory_count() + 1 + usize::from(players) * BOARD_TOKENS + 1
            );
            for (token, in_play) in position.tokens.iter().zip(in_play) {
                assert!(in_play || token.iter().all(|&feature| feature == 0.0));
            }
        }
    }

    #[test]
    fn token_types_cover_every_role() {
        let highest = TOKEN_TYPES.iter().copied().max().expect("tokens exist");

        assert_eq!(usize::from(highest) + 1, TOKEN_TYPE_COUNT);
        assert_eq!(TOKEN_TYPES[CENTER_TOKEN], CENTER_ROLE);
        assert_eq!(TOKEN_TYPES[FIRST_BOARD_TOKEN], FIRST_BOARD_ROLE);
    }
}
