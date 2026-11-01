//! HTTP server for the Azul front: a JSON API over games, kept on disk when
//! given a store, and network sessions in memory, and the built front as
//! static files.

mod api;
mod auth;
mod search;
mod session;
mod sessions_api;
mod store;
mod view;

use std::path::Path;
use std::sync::Arc;

use axum::Router;
use tower_http::services::ServeDir;

pub use api::{AiTurn, ApiError, AppState, MAX_SIMULATIONS, NewGame, SearchRequest, router};
pub use auth::{Account, Authenticator, SESSION_COOKIE};
pub use search::{BySeats, PuctSearcher, Searcher};
pub use session::{
    AiJob, IDLE_TIMEOUT, SEATS, SeatKind, SeatView, Session, SessionError, SessionView,
};
pub use sessions_api::{
    DEFAULT_SIMULATIONS, NewSession, SEAT_TOKEN_HEADER, SeatGrant, SessionApiError,
};
pub use store::{GameStore, MAX_AGE};
pub use view::{
    AnalysisView, CellView, ColorView, FloorView, GameView, LineView, MoveAnalysis, MoveView,
    OutOfBoard, PlayerView,
};

/// The API, with every other path served from `static_dir`; idle sessions
/// are dropped in the background, hence a Tokio runtime is needed.
pub fn app(state: AppState, static_dir: &Path) -> Router {
    let state = Arc::new(state);
    sessions_api::spawn_purge(Arc::clone(&state));
    router(state).fallback_service(ServeDir::new(static_dir))
}
