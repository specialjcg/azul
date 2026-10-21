//! HTTP server for the Azul front: a JSON API over games in memory, and
//! the built front as static files.

mod api;
mod search;
mod view;

use std::path::Path;
use std::sync::Arc;

use axum::Router;
use tower_http::services::ServeDir;

pub use api::{AiTurn, ApiError, AppState, MAX_SIMULATIONS, NewGame, SearchRequest, router};
pub use search::{PuctSearcher, Searcher};
pub use view::{
    AnalysisView, CellView, ColorView, FloorView, GameView, LineView, MoveAnalysis, MoveView,
    OutOfBoard, PlayerView,
};

/// The API, with every other path served from `static_dir`.
pub fn app(state: AppState, static_dir: &Path) -> Router {
    router(Arc::new(state)).fallback_service(ServeDir::new(static_dir))
}
