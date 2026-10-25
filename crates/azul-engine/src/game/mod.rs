//! A full game of two to four players: drafting turns, end of round, end of game.

mod deal;
mod supply;
mod table;

pub use deal::{Deal, DealError};

use thiserror::Error;

use crate::board::PlayerBoard;
use crate::{Color, Destination, Move, Row, Source, TileCounts};
use supply::Supply;
use table::Table;

/// Most players a game has.
pub const MAX_PLAYER_COUNT: usize = 4;

/// One of the players, numbered from 0 in turn order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "u8"))]
pub struct PlayerId(u8);

impl PlayerId {
    /// The player who starts the game.
    pub const FIRST: Self = Self(0);
    /// The player after the first.
    pub const SECOND: Self = Self(1);

    /// The player at `index` in turn order, rejecting values outside `0..4`.
    #[must_use]
    pub fn new(index: u8) -> Option<Self> {
        (usize::from(index) < MAX_PLAYER_COUNT).then_some(Self(index))
    }

    /// The opponent, in a two-player game.
    #[must_use]
    pub const fn opponent(self) -> Self {
        Self(self.0 ^ 1)
    }

    /// Zero-based place of this player in turn order.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

impl From<PlayerId> for u8 {
    fn from(player: PlayerId) -> Self {
        player.0
    }
}

impl TryFrom<u8> for PlayerId {
    type Error = String;

    fn try_from(index: u8) -> Result<Self, Self::Error> {
        Self::new(index).ok_or_else(|| format!("no player {index}"))
    }
}

/// Final result of a game.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Outcome {
    /// One player won (on score, then on complete rows).
    Winner(PlayerId),
    /// Several players share the best score and the most complete rows.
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
    /// One board per seat; only the first `player_count` are in play.
    boards: [PlayerBoard; MAX_PLAYER_COUNT],
    player_count: u8,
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
    /// Starts a two-player game whose every draw is determined by `seed`.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self::start(2, seed)
    }

    /// Starts a game of `players`, from two to four, whose every draw is
    /// determined by `seed`. Two players share 5 factories, three 7, four 9.
    #[must_use]
    pub fn with_players(players: u8, seed: u64) -> Option<Self> {
        (2..=4)
            .contains(&players)
            .then(|| Self::start(players, seed))
    }

    fn start(players: u8, seed: u64) -> Self {
        let mut supply = Supply::new(seed);
        let mut table = Table::new(2 * players + 1);
        table.refill(&mut supply);
        Self {
            boards: [PlayerBoard::default(); MAX_PLAYER_COUNT],
            player_count: players,
            table,
            supply,
            current_player: PlayerId::FIRST,
            next_round_first_player: PlayerId::FIRST,
            round: 1,
            outcome: None,
        }
    }

    /// Number of players.
    #[must_use]
    pub const fn player_count(&self) -> usize {
        self.player_count as usize
    }

    /// Every player, in turn order.
    pub fn players(&self) -> impl Iterator<Item = PlayerId> + use<> {
        (0..self.player_count).map(PlayerId)
    }

    /// Number of factories in play: the first ones of [`FactoryId::ALL`](crate::FactoryId::ALL).
    #[must_use]
    pub const fn factory_count(&self) -> usize {
        self.table.factory_count()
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

    /// Players with the best score, then the most complete rows: the winner
    /// alone, or every player sharing a draw.
    #[must_use]
    pub fn leaders(&self) -> Vec<PlayerId> {
        let ranking = |player: PlayerId| {
            let board = self.board(player);
            (board.score(), board.wall().complete_row_count())
        };
        let best = self.players().map(ranking).max();
        self.players()
            .filter(|&player| Some(ranking(player)) == best)
            .collect()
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
            self.current_player = PlayerId((player.0 + 1) % self.player_count);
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

    fn boards_in_play(&mut self) -> &mut [PlayerBoard] {
        &mut self.boards[..usize::from(self.player_count)]
    }

    fn end_round(&mut self) {
        let in_play = usize::from(self.player_count);
        for board in &mut self.boards[..in_play] {
            let mut discarded = board.tile_wall();
            self.supply.discard(&mut discarded);
        }
        if self
            .boards_in_play()
            .iter()
            .any(|board| board.wall().has_complete_row())
        {
            for board in self.boards_in_play() {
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
        match self.leaders()[..] {
            [winner] => Outcome::Winner(winner),
            _ => Outcome::Draw,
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

        assert_eq!(game.current_player(), PlayerId::FIRST);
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

        assert_eq!(game.current_player(), PlayerId::SECOND);
    }

    #[test]
    fn random_game_ends_with_an_outcome() {
        let game = play_random_game(23, |_| {});

        assert!(game.outcome().is_some());
        assert!(game.legal_moves().is_empty());
        assert!(
            [PlayerId::FIRST, PlayerId::SECOND]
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
            let holder_now = [PlayerId::FIRST, PlayerId::SECOND]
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
        game.boards[PlayerId::FIRST.index()] = almost_complete_row;

        game.end_round();

        // Row of five scores 1 + 2 + 3 + 4 + 5, plus 2 for the complete row.
        assert_eq!(game.board(PlayerId::FIRST).score().value(), 17);
        assert_eq!(game.outcome(), Some(Outcome::Winner(PlayerId::FIRST)));
    }

    #[test]
    fn score_tie_goes_to_player_with_more_complete_rows() {
        let mut game = Game::new(43);
        game.boards[0] = board_with_wall(&first_column_cells());
        game.boards[1] = board_with_wall(&first_row_cells());

        assert_eq!(
            game.board(PlayerId::FIRST).score(),
            game.board(PlayerId::SECOND).score()
        );
        assert_eq!(game.decide_outcome(), Outcome::Winner(PlayerId::SECOND));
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

    /// Plays uniformly random legal moves in a game of `players` until it ends.
    fn play_random_game_of(players: u8, seed: u64, mut after_each_move: impl FnMut(&Game)) -> Game {
        let mut game = Game::with_players(players, seed).expect("valid player count");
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
    fn two_three_and_four_players_get_five_seven_and_nine_factories() {
        let factory_counts: Vec<_> = (2..=4)
            .map(|players| Game::with_players(players, 61).map(|game| game.factory_count()))
            .collect();

        assert_eq!(factory_counts, vec![Some(5), Some(7), Some(9)]);
    }

    #[test]
    fn games_take_two_to_four_players() {
        assert!(Game::with_players(1, 61).is_none());
        assert!(Game::with_players(5, 61).is_none());
        assert_eq!(Game::with_players(2, 61), Some(Game::new(61)));
    }

    #[test]
    fn every_factory_of_a_four_player_game_is_dealt() {
        let game = Game::with_players(4, 67).expect("valid player count");

        for factory_id in &FactoryId::ALL[..game.factory_count()] {
            assert_eq!(
                usize::from(game.tiles(Source::Factory(*factory_id)).total()),
                table::TILES_PER_FACTORY
            );
        }
    }

    #[test]
    fn moves_come_only_from_the_factories_in_play() {
        let game = Game::with_players(3, 71).expect("valid player count");

        assert!(game.legal_moves().iter().all(|chosen| match chosen.source {
            Source::Factory(factory_id) => factory_id.index() < 7,
            Source::Center => true,
        }));
    }

    #[test]
    fn turns_go_round_every_player() {
        let mut game = Game::with_players(3, 73).expect("valid player count");
        let mut turns = vec![game.current_player()];

        for _ in 0..3 {
            let chosen = game.legal_moves()[0];
            game.play(chosen).expect("legal move");
            turns.push(game.current_player());
        }

        let players: Vec<_> = game.players().collect();
        assert_eq!(players.len(), 3);
        assert_eq!(turns, [players.clone(), vec![players[0]]].concat());
    }

    #[test]
    fn four_player_game_ends_with_every_tile_kept() {
        let game = play_random_game_of(4, 79, |game| assert_eq!(tile_count(game), TOTAL_TILES));

        assert!(game.outcome().is_some());
        assert!(
            game.players()
                .any(|player| game.board(player).wall().has_complete_row())
        );
    }

    #[test]
    fn tied_players_share_the_lead() {
        let game = Game::with_players(3, 97).expect("valid player count");

        assert_eq!(game.leaders(), game.players().collect::<Vec<_>>());
    }

    #[test]
    fn lone_leader_heads_the_ranking() {
        let mut game = Game::with_players(4, 101).expect("valid player count");
        let last = game.players().nth(3).expect("four players");
        game.boards[last.index()] = board_with_wall(&first_row_cells()[..2]);

        assert_eq!(game.leaders(), vec![last]);
    }

    #[test]
    fn highest_score_of_three_players_wins() {
        let mut game = Game::with_players(3, 83).expect("valid player count");
        let third = game.players().nth(2).expect("three players");
        game.boards[third.index()] = board_with_wall(&first_row_cells()[..3]);

        assert_eq!(game.decide_outcome(), Outcome::Winner(third));
    }

    #[test]
    fn score_tie_among_three_goes_to_more_complete_rows() {
        let mut game = Game::with_players(3, 89).expect("valid player count");
        game.boards[0] = board_with_wall(&first_row_cells());
        game.boards[2] = board_with_wall(&first_column_cells());

        assert_eq!(game.decide_outcome(), Outcome::Winner(PlayerId::FIRST));
    }

    #[test]
    fn leaders_tied_on_score_and_rows_share_the_game() {
        let mut game = Game::with_players(3, 97).expect("valid player count");
        game.boards[1] = board_with_wall(&first_row_cells()[..2]);
        game.boards[2] = board_with_wall(&first_row_cells()[..2]);

        assert_eq!(game.decide_outcome(), Outcome::Draw);
    }

    #[test]
    fn players_are_numbered_from_zero_to_three() {
        assert_eq!(PlayerId::new(0), Some(PlayerId::FIRST));
        assert_eq!(PlayerId::new(1), Some(PlayerId::SECOND));
        assert_eq!(PlayerId::new(3).map(PlayerId::index), Some(3));
        assert_eq!(PlayerId::new(4), None);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn players_serialize_as_their_number() {
        assert_eq!(
            serde_json::to_string(&PlayerId::SECOND).expect("players serialize"),
            "1"
        );
        assert!(serde_json::from_str::<PlayerId>("4").is_err());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn serialized_four_player_game_comes_back() {
        let mut original = Game::with_players(4, 101).expect("valid player count");
        let opening = original.legal_moves()[0];
        original.play(opening).expect("legal move");
        let json = serde_json::to_string(&original).expect("games serialize");
        let mut copy: Game = serde_json::from_str(&json).expect("games deserialize");

        original.reseed(3);
        copy.reseed(3);

        assert_eq!(copy, original);
    }

    #[test]
    fn deal_is_refused_beyond_two_players() {
        let mut game = Game::with_players(3, 103).expect("valid player count");

        assert_eq!(game.redeal(Deal::default()), Err(DealError::NotTwoPlayers));
    }

    proptest::proptest! {
        #[test]
        fn tiles_are_never_created_nor_lost(seed in proptest::prelude::any::<u64>()) {
            play_random_game(seed, |game| assert_eq!(tile_count(game), TOTAL_TILES));
        }

        #[test]
        fn tiles_are_kept_at_any_player_count(players in 2u8..=4, seed in proptest::prelude::any::<u64>()) {
            play_random_game_of(players, seed, |game| assert_eq!(tile_count(game), TOTAL_TILES));
        }
    }
}
