//! A full two-player game: drafting turns, end of round, end of game.

mod deal;
mod supply;
mod table;

pub use deal::{Deal, DealError};

use std::cmp::Ordering;

use thiserror::Error;

use crate::board::PlayerBoard;
use crate::{Color, Destination, Move, Row, Source, TileCounts};
use supply::Supply;
use table::Table;

/// One of the two players.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum PlayerId {
    /// The player who starts the game.
    First,
    /// The other player.
    Second,
}

impl PlayerId {
    /// The opponent.
    #[must_use]
    pub const fn opponent(self) -> Self {
        match self {
            Self::First => Self::Second,
            Self::Second => Self::First,
        }
    }

    const fn index(self) -> usize {
        self as usize
    }
}

const PLAYER_COUNT: usize = 2;

/// Final result of a game.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Outcome {
    /// One player won (on score, then on complete rows).
    Winner(PlayerId),
    /// Same score and same number of complete rows.
    Draw,
}

/// Why a move was rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum IllegalMove {
    /// The game is already over.
    #[error("game is over")]
    GameOver,
    /// The source holds no tile of that color.
    #[error("source has no {0:?} tile")]
    ColorNotInSource(Color),
    /// The pattern line holds another color, is full, or the wall row has the color.
    #[error("row {0:?} cannot take {1:?}")]
    RowRefusesColor(Row, Color),
}

/// Complete game state. Cloning it is cheap enough for tree search.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Game {
    boards: [PlayerBoard; PLAYER_COUNT],
    table: Table,
    supply: Supply,
    current_player: PlayerId,
    /// Last taker of the token. Kept across rounds on purpose: if nobody takes
    /// from the center, the previous first player starts again.
    next_round_first_player: PlayerId,
    round: u8,
    outcome: Option<Outcome>,
}

impl Game {
    /// Starts a game whose every draw is determined by `seed`.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        let mut supply = Supply::new(seed);
        let mut table = Table::default();
        table.refill(&mut supply);
        Self {
            boards: [PlayerBoard::default(); PLAYER_COUNT],
            table,
            supply,
            current_player: PlayerId::First,
            next_round_first_player: PlayerId::First,
            round: 1,
            outcome: None,
        }
    }

    /// Player whose turn it is.
    #[must_use]
    pub const fn current_player(&self) -> PlayerId {
        self.current_player
    }

    /// Board of `player`.
    #[must_use]
    pub const fn board(&self, player: PlayerId) -> &PlayerBoard {
        &self.boards[player.index()]
    }

    /// Tiles currently in `source`.
    #[must_use]
    pub fn tiles(&self, source: Source) -> &TileCounts {
        self.table.tiles(source)
    }

    /// Whether the first player token still waits in the center this round.
    #[must_use]
    pub const fn is_first_player_token_in_center(&self) -> bool {
        self.table.has_first_player_token()
    }

    /// Current round, starting at 1.
    #[must_use]
    pub const fn round(&self) -> u8 {
        self.round
    }

    /// Result, once the game is over.
    #[must_use]
    pub const fn outcome(&self) -> Option<Outcome> {
        self.outcome
    }

    /// Replaces the generator for every future draw, keeping the position.
    ///
    /// Tree search calls this on each copy of the game so that it never
    /// relies on the real, hidden order of the bag (determinization).
    pub fn reseed(&mut self, seed: u64) {
        self.supply.reseed(seed);
    }

    /// Every move the current player may make. Empty once the game is over.
    #[must_use]
    pub fn legal_moves(&self) -> Vec<Move> {
        if self.outcome.is_some() {
            return Vec::new();
        }
        let board = self.board(self.current_player);
        self.table
            .picks()
            .flat_map(|(source, color)| {
                Row::ALL
                    .into_iter()
                    .filter(move |&row| board.can_receive(row, color))
                    .map(Destination::PatternLine)
                    .chain(std::iter::once(Destination::Floor))
                    .map(move |destination| Move {
                        source,
                        color,
                        destination,
                    })
            })
            .collect()
    }

    /// Plays a move, then resolves the end of round and end of game if reached.
    ///
    /// # Errors
    ///
    /// Returns [`IllegalMove`] when the game is over, the source lacks the
    /// color, or the chosen row cannot take it. The state is then unchanged.
    pub fn play(&mut self, chosen: Move) -> Result<(), IllegalMove> {
        self.check(chosen)?;
        let player = self.current_player;
        let taken = self.table.take(chosen.source, chosen.color);
        let board = &mut self.boards[player.index()];
        if taken.with_first_player_token {
            board.take_first_player_token();
            self.next_round_first_player = player;
        }
        let overflow = board.receive(chosen.color, taken.amount, chosen.destination);
        let mut discarded = TileCounts::default();
        discarded.add(chosen.color, overflow);
        self.supply.discard(&mut discarded);

        if self.table.is_empty() {
            self.end_round();
        } else {
            self.current_player = player.opponent();
        }
        Ok(())
    }

    fn check(&self, chosen: Move) -> Result<(), IllegalMove> {
        if self.outcome.is_some() {
            return Err(IllegalMove::GameOver);
        }
        if self.table.tiles(chosen.source).count(chosen.color) == 0 {
            return Err(IllegalMove::ColorNotInSource(chosen.color));
        }
        if let Destination::PatternLine(row) = chosen.destination
            && !self
                .board(self.current_player)
                .can_receive(row, chosen.color)
        {
            return Err(IllegalMove::RowRefusesColor(row, chosen.color));
        }
        Ok(())
    }

    fn end_round(&mut self) {
        for board in &mut self.boards {
            let mut discarded = board.tile_wall();
            self.supply.discard(&mut discarded);
        }
        if self
            .boards
            .iter()
            .any(|board| board.wall().has_complete_row())
        {
            for board in &mut self.boards {
                board.apply_end_bonus();
            }
            self.outcome = Some(self.decide_outcome());
            return;
        }
        self.table.refill(&mut self.supply);
        self.round += 1;
        self.current_player = self.next_round_first_player;
    }

    /// Highest score wins; ties go to the most complete rows.
    fn decide_outcome(&self) -> Outcome {
        let ranking = |player: PlayerId| {
            let board = self.board(player);
            (board.score(), board.wall().complete_row_count())
        };
        match ranking(PlayerId::First).cmp(&ranking(PlayerId::Second)) {
            Ordering::Greater => Outcome::Winner(PlayerId::First),
            Ordering::Less => Outcome::Winner(PlayerId::Second),
            Ordering::Equal => Outcome::Draw,
        }
    }
}

#[cfg(test)]
mod tests {
    use rand_chacha::ChaCha8Rng;
    use rand_chacha::rand_core::{Rng, SeedableRng};

    use super::*;
    use crate::FactoryId;

    const TOTAL_TILES: u32 = 100;
    const MOVE_LIMIT: usize = 1_000;

    fn first_factory() -> Source {
        Source::Factory(FactoryId::new(0).expect("factory 0 exists"))
    }

    fn tile_count(game: &Game) -> u32 {
        game.boards.iter().map(PlayerBoard::tile_count).sum::<u32>()
            + game.table.tile_count()
            + game.supply.tile_count()
    }

    fn random_index(chooser: &mut ChaCha8Rng, length: usize) -> usize {
        let length = u64::try_from(length.max(1)).expect("move list fits in u64");
        usize::try_from(chooser.next_u64() % length).expect("index is below the move count")
    }

    /// Plays uniformly random legal moves until the game ends.
    fn play_random_game(seed: u64, mut after_each_move: impl FnMut(&Game)) -> Game {
        let mut game = Game::new(seed);
        let mut chooser = ChaCha8Rng::seed_from_u64(seed);
        for _ in 0..MOVE_LIMIT {
            let moves = game.legal_moves();
            let Some(&chosen) = moves.get(random_index(&mut chooser, moves.len())) else {
                break;
            };
            game.play(chosen).expect("legal moves are playable");
            after_each_move(&game);
        }
        game
    }

    #[test]
    fn new_game_fills_factories_and_first_player_starts() {
        let game = Game::new(5);

        assert_eq!(game.current_player(), PlayerId::First);
        assert_eq!(
            usize::from(game.tiles(first_factory()).total()),
            table::TILES_PER_FACTORY
        );
        assert!(game.tiles(Source::Center).is_empty());
        assert_eq!(game.outcome(), None);
    }

    #[cfg(feature = "serde")]
    fn midgame(seed: u64) -> Game {
        let mut game = Game::new(seed);
        for _ in 0..7 {
            let chosen = game.legal_moves()[0];
            game.play(chosen).expect("legal moves are playable");
        }
        game
    }

    #[cfg(feature = "serde")]
    #[test]
    fn serialized_game_plays_on_like_the_original_once_reseeded() {
        let mut original = midgame(4);
        let json = serde_json::to_string(&original).expect("games serialize");
        let mut copy: Game = serde_json::from_str(&json).expect("games deserialize");

        original.reseed(8);
        copy.reseed(8);

        assert_eq!(copy, original);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn serialized_game_does_not_reveal_the_draws() {
        let mut reseeded = midgame(4);
        reseeded.reseed(99);

        assert_eq!(
            serde_json::to_string(&reseeded).expect("games serialize"),
            serde_json::to_string(&midgame(4)).expect("games serialize")
        );
    }

    #[test]
    fn same_seed_gives_same_game() {
        assert_eq!(Game::new(9), Game::new(9));
    }

    #[test]
    fn every_legal_move_takes_an_available_color() {
        let game = Game::new(11);

        let moves = game.legal_moves();

        assert!(!moves.is_empty());
        assert!(
            moves
                .iter()
                .all(|chosen| game.tiles(chosen.source).count(chosen.color) > 0)
        );
        assert!(
            moves
                .iter()
                .any(|chosen| chosen.destination == Destination::Floor)
        );
    }

    #[test]
    fn rejects_color_absent_from_source() {
        let mut game = Game::new(13);
        let absent = Color::ALL
            .into_iter()
            .find(|&color| game.tiles(first_factory()).count(color) == 0)
            .expect("a factory of four tiles lacks at least one color");
        let before = game.clone();

        let result = game.play(Move {
            source: first_factory(),
            color: absent,
            destination: Destination::Floor,
        });

        assert_eq!(result, Err(IllegalMove::ColorNotInSource(absent)));
        assert_eq!(game, before);
    }

    #[test]
    fn rejects_row_holding_another_color() {
        let mut game = Game::new(17);
        let first_color = game
            .tiles(first_factory())
            .colors()
            .next()
            .expect("factory is full");
        let row = Row::new(4).expect("row 4 exists");
        game.play(Move {
            source: first_factory(),
            color: first_color,
            destination: Destination::PatternLine(row),
        })
        .expect("empty line takes any color");
        let second_factory = Source::Factory(FactoryId::new(1).expect("factory 1 exists"));
        let second_player_color = game.tiles(second_factory).colors().next();
        game.play(Move {
            source: second_factory,
            color: second_player_color.expect("factory is full"),
            destination: Destination::Floor,
        })
        .expect("floor takes any color");
        let other_color = game
            .tiles(Source::Center)
            .colors()
            .find(|&color| color != first_color)
            .expect("center holds the factory's other colors");

        let result = game.play(Move {
            source: Source::Center,
            color: other_color,
            destination: Destination::PatternLine(row),
        });

        assert_eq!(result, Err(IllegalMove::RowRefusesColor(row, other_color)));
    }

    #[test]
    fn turns_alternate_within_a_round() {
        let mut game = Game::new(19);
        let chosen = game.legal_moves()[0];

        game.play(chosen).expect("legal move");

        assert_eq!(game.current_player(), PlayerId::Second);
    }

    #[test]
    fn random_game_ends_with_an_outcome() {
        let game = play_random_game(23, |_| {});

        assert!(game.outcome().is_some());
        assert!(game.legal_moves().is_empty());
        assert!(
            [PlayerId::First, PlayerId::Second]
                .into_iter()
                .any(|player| game.board(player).wall().has_complete_row())
        );
    }

    #[test]
    fn finished_game_rejects_moves() {
        let mut game = play_random_game(29, |_| {});
        let any_move = Move {
            source: Source::Center,
            color: Color::Blue,
            destination: Destination::Floor,
        };

        assert_eq!(game.play(any_move), Err(IllegalMove::GameOver));
    }

    /// Board whose wall holds one tile per `(row, color)`, placed in order.
    fn board_with_wall(cells: &[(Row, Color)]) -> PlayerBoard {
        let mut board = PlayerBoard::default();
        for &(row, color) in cells {
            board.receive(color, row.capacity(), Destination::PatternLine(row));
            board.tile_wall();
        }
        board
    }

    fn first_row_cells() -> Vec<(Row, Color)> {
        let first_row = Row::new(0).expect("row 0 exists");
        Color::ALL.map(|color| (first_row, color)).to_vec()
    }

    fn first_column_cells() -> Vec<(Row, Color)> {
        Row::ALL
            .into_iter()
            .map(|row| {
                let color = Color::ALL
                    .into_iter()
                    .find(|&color| crate::board::Wall::column_of(row, color) == 0)
                    .expect("every row has a color in column 0");
                (row, color)
            })
            .collect()
    }

    #[test]
    fn first_taker_from_center_starts_next_round() {
        let mut token_holder = None;
        let mut round_changes = 0;

        play_random_game(37, |game| {
            let holder_now = [PlayerId::First, PlayerId::Second]
                .into_iter()
                .find(|&player| game.board(player).floor().has_first_player_token());
            if let (Some(holder), None, None) = (token_holder, holder_now, game.outcome()) {
                assert_eq!(game.current_player(), holder);
                round_changes += 1;
            }
            token_holder = holder_now;
        });

        assert!(round_changes > 0, "no round change observed");
    }

    #[test]
    fn game_ends_with_end_bonus_added_to_score() {
        let mut game = Game::new(41);
        let mut almost_complete_row = board_with_wall(&first_row_cells()[..4]);
        almost_complete_row.receive(Color::White, 1, Destination::PatternLine(Row::ALL[0]));
        game.boards[PlayerId::First.index()] = almost_complete_row;

        game.end_round();

        // Row of five scores 1 + 2 + 3 + 4 + 5, plus 2 for the complete row.
        assert_eq!(game.board(PlayerId::First).score().value(), 17);
        assert_eq!(game.outcome(), Some(Outcome::Winner(PlayerId::First)));
    }

    #[test]
    fn score_tie_goes_to_player_with_more_complete_rows() {
        let mut game = Game::new(43);
        game.boards = [
            board_with_wall(&first_column_cells()),
            board_with_wall(&first_row_cells()),
        ];

        assert_eq!(
            game.board(PlayerId::First).score(),
            game.board(PlayerId::Second).score()
        );
        assert_eq!(game.decide_outcome(), Outcome::Winner(PlayerId::Second));
    }

    /// Plays the first legal move until a new round starts.
    fn play_until_next_round(game: &mut Game) {
        let starting_round = game.round();
        while game.round() == starting_round {
            let chosen = game.legal_moves()[0];
            game.play(chosen).expect("legal move");
        }
    }

    #[test]
    fn first_player_token_starts_in_center() {
        assert!(Game::new(59).is_first_player_token_in_center());
    }

    #[test]
    fn first_player_token_leaves_center_with_first_center_pick() {
        let mut game = Game::new(59);
        game.play(game.legal_moves()[0]).expect("legal move");
        let center_pick = game
            .legal_moves()
            .into_iter()
            .find(|candidate| candidate.source == Source::Center)
            .expect("factory leftovers are in the center");

        game.play(center_pick).expect("legal move");

        assert!(!game.is_first_player_token_in_center());
    }

    #[test]
    fn game_starts_at_round_one() {
        assert_eq!(Game::new(53).round(), 1);
    }

    #[test]
    fn round_counter_advances_when_factories_are_refilled() {
        let mut game = Game::new(53);

        play_until_next_round(&mut game);

        assert_eq!(game.round(), 2);
    }

    #[test]
    fn same_reseed_gives_same_next_round() {
        let mut game = Game::new(47);
        let mut copy = game.clone();

        game.reseed(1);
        copy.reseed(1);
        play_until_next_round(&mut game);
        play_until_next_round(&mut copy);

        assert_eq!(game, copy);
    }

    #[test]
    fn different_reseed_changes_next_round_draws() {
        let mut game = Game::new(47);
        let mut copy = game.clone();

        game.reseed(1);
        copy.reseed(2);
        play_until_next_round(&mut game);
        play_until_next_round(&mut copy);

        assert_ne!(game.table, copy.table);
    }

    proptest::proptest! {
        #[test]
        fn tiles_are_never_created_nor_lost(seed in proptest::prelude::any::<u64>()) {
            play_random_game(seed, |game| assert_eq!(tile_count(game), TOTAL_TILES));
        }
    }
}
