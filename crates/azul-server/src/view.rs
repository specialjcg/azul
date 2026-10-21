//! What the front sees: the game and the search, as JSON.

use azul_engine::board::{PlayerBoard, Wall};
use azul_engine::{
    Color, Destination, FactoryId, Game, Move, Outcome, PlayerId, Row, Source, TileCounts,
};
use azul_mcts::SearchReport;
use serde::{Deserialize, Serialize};

/// A tile color, by name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ColorView {
    /// See [`Color::Blue`].
    Blue,
    /// See [`Color::Yellow`].
    Yellow,
    /// See [`Color::Red`].
    Red,
    /// See [`Color::Black`].
    Black,
    /// See [`Color::White`].
    White,
}

impl From<Color> for ColorView {
    fn from(color: Color) -> Self {
        match color {
            Color::Blue => Self::Blue,
            Color::Yellow => Self::Yellow,
            Color::Red => Self::Red,
            Color::Black => Self::Black,
            Color::White => Self::White,
        }
    }
}

impl From<ColorView> for Color {
    fn from(color: ColorView) -> Self {
        match color {
            ColorView::Blue => Self::Blue,
            ColorView::Yellow => Self::Yellow,
            ColorView::Red => Self::Red,
            ColorView::Black => Self::Black,
            ColorView::White => Self::White,
        }
    }
}

/// A move: `factory` is `None` for the center, `line` is `None` for the floor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MoveView {
    /// Factory index (`0..5`), or `None` for the center.
    pub factory: Option<u8>,
    /// Color taken.
    pub color: ColorView,
    /// Pattern line index (`0..5`), or `None` for the floor.
    pub line: Option<u8>,
}

impl From<Move> for MoveView {
    fn from(chosen: Move) -> Self {
        let factory = match chosen.source {
            Source::Factory(id) => u8::try_from(id.index()).ok(),
            Source::Center => None,
        };
        let line = match chosen.destination {
            Destination::PatternLine(row) => u8::try_from(row.index()).ok(),
            Destination::Floor => None,
        };
        Self {
            factory,
            color: chosen.color.into(),
            line,
        }
    }
}

/// A move naming a factory or a line that does not exist.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("no such factory or pattern line")]
pub struct OutOfBoard;

impl TryFrom<MoveView> for Move {
    type Error = OutOfBoard;

    fn try_from(view: MoveView) -> Result<Self, OutOfBoard> {
        let source = match view.factory {
            Some(index) => Source::Factory(FactoryId::new(index).ok_or(OutOfBoard)?),
            None => Source::Center,
        };
        let destination = match view.line {
            Some(index) => Destination::PatternLine(Row::new(index).ok_or(OutOfBoard)?),
            None => Destination::Floor,
        };
        Ok(Self {
            source,
            color: view.color.into(),
            destination,
        })
    }
}

/// One pattern line.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LineView {
    /// Slots of the line (its index plus one).
    pub capacity: u8,
    /// Color of the tiles on it, if any.
    pub color: Option<ColorView>,
    /// Tiles on it.
    pub count: u8,
}

/// One cell of the wall.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CellView {
    /// Color the cell takes.
    pub color: ColorView,
    /// Whether a tile sits on it.
    pub filled: bool,
}

/// The floor line.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FloorView {
    /// Whether the first player token is on it.
    pub first_player_token: bool,
    /// Tiles on it.
    pub tiles: Vec<ColorView>,
    /// Points it will cost at the end of the round.
    pub penalty: u16,
}

/// One player's board.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PlayerView {
    /// Current score.
    pub score: u16,
    /// Pattern lines, top to bottom.
    pub lines: Vec<LineView>,
    /// Wall cells, row by row.
    pub wall: Vec<CellView>,
    /// Floor line.
    pub floor: FloorView,
}

impl From<&PlayerBoard> for PlayerView {
    fn from(board: &PlayerBoard) -> Self {
        let lines = Row::ALL
            .iter()
            .map(|&row| {
                let content = board.pattern_lines().content(row);
                LineView {
                    capacity: row.capacity(),
                    color: content.map(|(color, _)| color.into()),
                    count: content.map_or(0, |(_, count)| count),
                }
            })
            .collect();
        let floor = board.floor();
        Self {
            score: board.score().value(),
            lines,
            wall: wall_cells(board.wall()),
            floor: FloorView {
                first_player_token: floor.has_first_player_token(),
                tiles: tile_list(floor.tiles()),
                penalty: floor.penalty(),
            },
        }
    }
}

/// Everything on the table, and the moves of the player to move.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct GameView {
    /// Identifier for later requests.
    pub id: u64,
    /// Round, from 1.
    pub round: u8,
    /// Seat to move: 0 for the first player, 1 for the second.
    pub current_player: u8,
    /// Whether the game is over.
    pub over: bool,
    /// Winning seat once over, `None` for a draw.
    pub winner: Option<u8>,
    /// Tiles of each factory.
    pub factories: Vec<Vec<ColorView>>,
    /// Tiles in the center.
    pub center: Vec<ColorView>,
    /// Whether the first player token is still in the center.
    pub first_player_token_in_center: bool,
    /// Boards of the first and second players.
    pub players: Vec<PlayerView>,
    /// Moves the player to move may play.
    pub legal_moves: Vec<MoveView>,
}

impl GameView {
    /// View of `game`, known as `id`.
    #[must_use]
    pub fn new(id: u64, game: &Game) -> Self {
        let outcome = game.outcome();
        Self {
            id,
            round: game.round(),
            current_player: seat(game.current_player()),
            over: outcome.is_some(),
            winner: match outcome {
                Some(Outcome::Winner(player)) => Some(seat(player)),
                Some(Outcome::Draw) | None => None,
            },
            factories: FactoryId::ALL
                .iter()
                .map(|&id| tile_list(game.tiles(Source::Factory(id))))
                .collect(),
            center: tile_list(game.tiles(Source::Center)),
            first_player_token_in_center: game.is_first_player_token_in_center(),
            players: [PlayerId::First, PlayerId::Second]
                .iter()
                .map(|&player| game.board(player).into())
                .collect(),
            legal_moves: game.legal_moves().into_iter().map(Into::into).collect(),
        }
    }
}

/// Root statistics of one move.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MoveAnalysis {
    /// The move.
    #[serde(rename = "move")]
    pub candidate: MoveView,
    /// Simulations through it.
    pub visits: u32,
    /// Prior given by the network.
    pub prior: f32,
    /// Mean result for the player to move, in `0..=1`.
    pub mean_value: f64,
}

/// What the search thinks of the position.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AnalysisView {
    /// Expected result for the player to move, in `0..=1`.
    pub value: f64,
    /// Explored moves, most visited first.
    pub moves: Vec<MoveAnalysis>,
}

impl From<&SearchReport> for AnalysisView {
    fn from(report: &SearchReport) -> Self {
        let visits: u32 = report.moves.iter().map(|stats| stats.visits).sum();
        let weighted: f64 = report
            .moves
            .iter()
            .map(|stats| f64::from(stats.visits) * stats.mean_value)
            .sum();
        let mut moves: Vec<MoveAnalysis> = report
            .moves
            .iter()
            .map(|stats| MoveAnalysis {
                candidate: stats.candidate.into(),
                visits: stats.visits,
                prior: stats.prior,
                mean_value: stats.mean_value,
            })
            .collect();
        // Reversed first: among equal visits the last one leads, as in `best_move`.
        moves.reverse();
        moves.sort_by_key(|analysis| std::cmp::Reverse(analysis.visits));
        Self {
            value: if visits == 0 {
                0.5
            } else {
                weighted / f64::from(visits)
            },
            moves,
        }
    }
}

const fn seat(player: PlayerId) -> u8 {
    match player {
        PlayerId::First => 0,
        PlayerId::Second => 1,
    }
}

fn tile_list(tiles: &TileCounts) -> Vec<ColorView> {
    Color::ALL
        .iter()
        .flat_map(|&color| std::iter::repeat_n(color.into(), usize::from(tiles.count(color))))
        .collect()
}

fn wall_cells(wall: &Wall) -> Vec<CellView> {
    let mut cells = Vec::with_capacity(Row::ALL.len() * Color::COUNT);
    for &row in &Row::ALL {
        let mut cells_of_row = [None; Color::COUNT];
        for &color in &Color::ALL {
            cells_of_row[Wall::column_of(row, color)] = Some(CellView {
                color: color.into(),
                filled: wall.has_color(row, color),
            });
        }
        cells.extend(cells_of_row.into_iter().flatten());
    }
    cells
}

#[cfg(test)]
mod tests {
    use super::*;
    use azul_mcts::MoveStats;

    #[test]
    fn every_legal_move_survives_the_round_trip() {
        let game = Game::new(1);

        for chosen in game.legal_moves() {
            assert_eq!(Move::try_from(MoveView::from(chosen)), Ok(chosen));
        }
    }

    #[test]
    fn a_sixth_factory_is_out_of_board() {
        let view = MoveView {
            factory: Some(5),
            color: ColorView::Red,
            line: Some(0),
        };

        assert_eq!(Move::try_from(view), Err(OutOfBoard));
    }

    #[test]
    fn a_new_game_deals_four_tiles_per_factory() {
        let view = GameView::new(7, &Game::new(2));

        assert_eq!(view.factories.len(), 5);
        assert!(view.factories.iter().all(|tiles| tiles.len() == 4));
        assert!(view.center.is_empty());
        assert!(view.first_player_token_in_center);
        assert!(!view.over);
    }

    #[test]
    fn wall_rows_shift_colors_one_column_right() {
        let view = GameView::new(0, &Game::new(3));
        let wall = &view.players[0].wall;

        assert_eq!(wall.len(), 25);
        assert_eq!(wall[0].color, ColorView::Blue);
        assert_eq!(wall[6].color, ColorView::Blue);
        assert!(wall.iter().all(|cell| !cell.filled));
    }

    #[test]
    fn a_played_move_fills_its_pattern_line() {
        let mut game = Game::new(4);
        let chosen = game
            .legal_moves()
            .into_iter()
            .find(|candidate| candidate.destination == Destination::PatternLine(Row::ALL[4]))
            .expect("the bottom line accepts any color");
        game.play(chosen).expect("legal move");

        let line = &GameView::new(0, &game).players[0].lines[4];

        assert_eq!(line.capacity, 5);
        assert_eq!(line.color, Some(chosen.color.into()));
        assert!(line.count > 0);
    }

    #[test]
    fn analysis_sorts_by_visits_and_weights_the_value() {
        let moves = Game::new(5).legal_moves();
        let report = SearchReport {
            moves: vec![
                MoveStats {
                    candidate: moves[0],
                    visits: 1,
                    mean_value: 0.0,
                    prior: 0.5,
                },
                MoveStats {
                    candidate: moves[1],
                    visits: 3,
                    mean_value: 1.0,
                    prior: 0.5,
                },
            ],
        };

        let analysis = AnalysisView::from(&report);

        assert_eq!(analysis.moves[0].visits, 3);
        assert!((analysis.value - 0.75).abs() < 1e-9);
    }

    #[test]
    fn analysis_leads_with_the_best_move_among_equal_visits() {
        let moves = Game::new(6).legal_moves();
        let stats = |candidate| MoveStats {
            candidate,
            visits: 2,
            mean_value: 0.5,
            prior: 0.5,
        };
        let report = SearchReport {
            moves: vec![stats(moves[0]), stats(moves[1])],
        };

        let analysis = AnalysisView::from(&report);

        let best = report.best_move().expect("a move was explored");
        assert_eq!(analysis.moves[0].candidate, MoveView::from(best));
    }

    #[test]
    fn moves_serialize_with_null_center_and_floor() {
        let view = MoveView {
            factory: None,
            color: ColorView::Black,
            line: None,
        };

        let json = serde_json::to_string(&view).expect("serializable");

        assert_eq!(json, r#"{"factory":null,"color":"black","line":null}"#);
    }
}
