//! The AI of the server, run by the browser: positions come from
//! `GET /api/games/{id}/position`, chosen moves go back as the API's moves.

use azul_engine::{Color, Destination, Game, Move, Source};
use azul_mcts::{Mcts, SearchConfig, SearchReport};
use azul_nn::{ModelConfig, NetworkEvaluator, default_device};
use serde::Serialize;
use wasm_bindgen::prelude::*;

/// A network loaded once, searching positions on demand.
#[wasm_bindgen]
pub struct Ai {
    evaluator: NetworkEvaluator,
}

#[wasm_bindgen]
impl Ai {
    /// Loads the weights of a `.bpk` file.
    ///
    /// # Errors
    ///
    /// Fails when the bytes are not weights of the default network.
    #[wasm_bindgen(constructor)]
    pub fn new(weights: Vec<u8>) -> Result<Self, JsError> {
        let evaluator =
            NetworkEvaluator::from_bytes(weights, ModelConfig::default(), default_device())
                .map_err(|error| JsError::new(&format!("{error:#}")))?;
        Ok(Self { evaluator })
    }

    /// Search of `simulations` simulations from `position` (the JSON of
    /// `/api/games/{id}/position`), as the JSON of the server's analysis:
    /// the AI plays its first move.
    ///
    /// # Errors
    ///
    /// Fails when the position is not a game.
    pub fn analyse(&self, position: &str, simulations: u32, seed: u64) -> Result<String, JsError> {
        let game: Game = serde_json::from_str(position)?;
        let report = Mcts::new(
            SearchConfig::puct(simulations),
            self.evaluator.clone(),
            seed,
        )
        .search(&game);
        Ok(serde_json::to_string(&Analysis::from(&report))?)
    }
}

/// The server's `AnalysisView`, which the front decodes.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct Analysis {
    value: f64,
    moves: Vec<MoveAnalysis>,
}

/// The server's `MoveAnalysis`.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
struct MoveAnalysis {
    #[serde(rename = "move")]
    candidate: MoveJson,
    visits: u32,
    prior: f32,
    mean_value: f64,
}

impl From<&SearchReport> for Analysis {
    fn from(report: &SearchReport) -> Self {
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
        // Same order as the server: among equal visits the last one leads.
        moves.reverse();
        moves.sort_by_key(|analysis| std::cmp::Reverse(analysis.visits));
        Self {
            value: report.value(),
            moves,
        }
    }
}

/// The server's `MoveView`.
#[derive(Debug, Serialize)]
struct MoveJson {
    factory: Option<usize>,
    color: &'static str,
    line: Option<usize>,
}

impl From<Move> for MoveJson {
    fn from(chosen: Move) -> Self {
        Self {
            factory: match chosen.source {
                Source::Factory(id) => Some(id.index()),
                Source::Center => None,
            },
            color: match chosen.color {
                Color::Blue => "blue",
                Color::Yellow => "yellow",
                Color::Red => "red",
                Color::Black => "black",
                Color::White => "white",
            },
            line: match chosen.destination {
                Destination::PatternLine(row) => Some(row.index()),
                Destination::Floor => None,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use azul_mcts::Playout;
    use azul_server::AnalysisView;

    #[test]
    fn analysis_reads_as_the_server_writes_it() {
        let report = Mcts::new(SearchConfig::puct(40), Playout::random(1), 2).search(&Game::new(3));

        assert_eq!(
            serde_json::to_value(Analysis::from(&report)).expect("analyses serialize"),
            serde_json::to_value(AnalysisView::from(&report)).expect("analyses serialize")
        );
    }
}
