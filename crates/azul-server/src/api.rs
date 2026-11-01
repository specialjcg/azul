//! Routes of the JSON API.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use axum::body::Bytes;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use azul_engine::{Game, Move};
use serde::{Deserialize, Serialize};

use crate::auth::{self, Account, Authenticator};
use crate::search::Searcher;
use crate::session::Session;
use crate::sessions_api;
use crate::store::GameStore;
use crate::view::{AnalysisView, GameView, MoveView};

/// Most simulations one request may ask for, unless the state sets another
/// limit.
pub const MAX_SIMULATIONS: u32 = 5_000;

/// Shared by every request: the games and sessions in progress and the
/// search.
pub struct AppState {
    games: Mutex<HashMap<u64, Game>>,
    sessions: Mutex<HashMap<String, Session>>,
    next_id: AtomicU64,
    next_seed: AtomicU64,
    max_simulations: u32,
    weights: Option<Bytes>,
    table_weights: Option<Bytes>,
    store: Option<GameStore>,
    authenticator: Option<Authenticator>,
    pub(crate) searcher: Box<dyn Searcher>,
}

impl AppState {
    /// No game yet; AI moves and analyses use `searcher`.
    #[must_use]
    pub fn new(searcher: Box<dyn Searcher>) -> Self {
        Self {
            games: Mutex::new(HashMap::new()),
            sessions: Mutex::new(HashMap::new()),
            next_id: AtomicU64::new(1),
            next_seed: AtomicU64::new(1),
            max_simulations: MAX_SIMULATIONS,
            weights: None,
            table_weights: None,
            store: None,
            authenticator: None,
            searcher,
        }
    }

    /// The same state, refusing requests for more than `max` simulations.
    #[must_use]
    pub fn with_max_simulations(self, max: u32) -> Self {
        Self {
            max_simulations: max,
            ..self
        }
    }

    /// The same state, naming the players logged in at eigenplay; without
    /// it everyone is a guest.
    #[must_use]
    pub fn with_authenticator(self, authenticator: Authenticator) -> Self {
        Self {
            authenticator: Some(authenticator),
            ..self
        }
    }

    pub(crate) const fn authenticator(&self) -> Option<&Authenticator> {
        self.authenticator.as_ref()
    }

    /// The account logged in through `headers`, `None` for a guest.
    pub(crate) fn account(&self, headers: &HeaderMap) -> Option<Account> {
        self.authenticator.as_ref()?.account(headers)
    }

    /// The same state, handing `weights` (a `.bpk` file) to browsers that
    /// run the AI themselves.
    #[must_use]
    pub fn with_weights(self, weights: Vec<u8>) -> Self {
        Self {
            weights: Some(Bytes::from(weights)),
            ..self
        }
    }

    /// The same state, handing `weights` to browsers for games of three or
    /// four players instead of the two-player ones.
    #[must_use]
    pub fn with_table_weights(self, weights: Vec<u8>) -> Self {
        Self {
            table_weights: Some(Bytes::from(weights)),
            ..self
        }
    }

    /// The same state, keeping its games in `store` and resuming those
    /// already there.
    #[must_use]
    pub fn with_store(self, store: GameStore) -> Self {
        let mut games = store.load();
        for game in games.values_mut() {
            game.reseed(self.fresh_seed());
        }
        let next_id = games.keys().max().map_or(1, |last| last + 1);
        Self {
            games: Mutex::new(games),
            next_id: AtomicU64::new(next_id),
            store: Some(store),
            ..self
        }
    }

    /// Most simulations one request may ask for.
    pub(crate) fn max_simulations(&self) -> u32 {
        self.max_simulations
    }

    fn game(&self, id: u64) -> Result<Game, ApiError> {
        self.lock_games()
            .get(&id)
            .cloned()
            .ok_or(ApiError::UnknownGame)
    }

    /// Plays `chosen` on the stored game, unless it changed meanwhile.
    fn play(&self, id: u64, chosen: Move) -> Result<GameView, ApiError> {
        let mut games = self.lock_games();
        let game = games.get_mut(&id).ok_or(ApiError::UnknownGame)?;
        game.play(chosen).map_err(|_| ApiError::IllegalMove)?;
        self.keep(id, game);
        Ok(GameView::new(id, game))
    }

    /// Stores `game` if the state has a store; a failure only loses the game
    /// on the next restart, so it is reported, not returned.
    fn keep(&self, id: u64, game: &Game) {
        if let Some(store) = &self.store
            && let Err(error) = store.save(id, game)
        {
            eprintln!("cannot store game {id}: {error}");
        }
    }

    fn lock_games(&self) -> std::sync::MutexGuard<'_, HashMap<u64, Game>> {
        self.games.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn lock_sessions(&self) -> std::sync::MutexGuard<'_, HashMap<String, Session>> {
        self.sessions.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// A seed no other deal or search of this server used.
    pub(crate) fn fresh_seed(&self) -> u64 {
        self.next_seed.fetch_add(1, Ordering::Relaxed) ^ clock_seed()
    }
}

/// Why a request failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ApiError {
    /// No game has this identifier.
    #[error("unknown game")]
    UnknownGame,
    /// The move is not legal in the current position.
    #[error("illegal move")]
    IllegalMove,
    /// The game is over: there is nothing to search.
    #[error("game over")]
    GameOver,
    /// Simulations outside `1..=<limit>`.
    #[error("simulations must be between 1 and {0}")]
    BadSimulations(u32),
    /// The server has no weights to hand out.
    #[error("no network weights")]
    NoWeights,
    /// The search thread failed.
    #[error("search failed")]
    SearchFailed,
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = match self {
            Self::UnknownGame | Self::NoWeights => StatusCode::NOT_FOUND,
            Self::IllegalMove | Self::GameOver => StatusCode::CONFLICT,
            Self::BadSimulations(_) => StatusCode::BAD_REQUEST,
            Self::SearchFailed => StatusCode::INTERNAL_SERVER_ERROR,
        };
        (status, self.to_string()).into_response()
    }
}

/// Body of `POST /api/games`.
#[derive(Debug, Default, Deserialize)]
pub struct NewGame {
    /// Seed of the deal; a fresh one when absent.
    pub seed: Option<u64>,
}

/// Body of the search routes.
#[derive(Debug, Deserialize)]
pub struct SearchRequest {
    /// Simulations to run.
    pub simulations: u32,
}

/// Answer of `POST /api/games/{id}/ai`.
#[derive(Debug, Serialize)]
pub struct AiTurn {
    /// The move the AI played.
    pub played: MoveView,
    /// The search that chose it.
    pub analysis: AnalysisView,
    /// The game after the move.
    pub game: GameView,
}

/// The `/api` routes over `state`, sessions included, and `/health`.
pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", get(|| async { "ok" }))
        .route("/api/model", get(show_weights))
        .route("/api/model/table", get(show_table_weights))
        .route("/api/games", post(create_game))
        .route("/api/games/{id}", get(show_game))
        .route("/api/games/{id}/position", get(show_position))
        .route("/api/games/{id}/moves", post(play_move))
        .route("/api/games/{id}/analysis", post(analyse))
        .route("/api/games/{id}/ai", post(ai_move))
        .merge(sessions_api::routes())
        .merge(auth::routes())
        .with_state(state)
}

/// The weights the server searches with, for the AI in the browser.
async fn show_weights(State(state): State<Arc<AppState>>) -> Result<Response, ApiError> {
    weights_response(state.weights.clone())
}

/// The weights of games of three or four, the two-player ones without them.
async fn show_table_weights(State(state): State<Arc<AppState>>) -> Result<Response, ApiError> {
    weights_response(
        state
            .table_weights
            .clone()
            .or_else(|| state.weights.clone()),
    )
}

fn weights_response(weights: Option<Bytes>) -> Result<Response, ApiError> {
    let weights = weights.ok_or(ApiError::NoWeights)?;
    Ok((
        [(header::CONTENT_TYPE, "application/octet-stream")],
        weights,
    )
        .into_response())
}

async fn create_game(
    State(state): State<Arc<AppState>>,
    body: Option<Json<NewGame>>,
) -> Json<GameView> {
    let Json(request) = body.unwrap_or_default();
    let seed = request.seed.unwrap_or_else(|| state.fresh_seed());
    let id = state.next_id.fetch_add(1, Ordering::Relaxed);
    let game = Game::new(seed);
    let view = GameView::new(id, &game);
    let mut games = state.lock_games();
    state.keep(id, &game);
    games.insert(id, game);
    Json(view)
}

async fn show_game(
    State(state): State<Arc<AppState>>,
    Path(id): Path<u64>,
) -> Result<Json<GameView>, ApiError> {
    Ok(Json(GameView::new(id, &state.game(id)?)))
}

/// The engine position, for an AI running in the browser; it carries no
/// generator, so it does not reveal the coming draws.
async fn show_position(
    State(state): State<Arc<AppState>>,
    Path(id): Path<u64>,
) -> Result<Json<Game>, ApiError> {
    Ok(Json(state.game(id)?))
}

async fn play_move(
    State(state): State<Arc<AppState>>,
    Path(id): Path<u64>,
    Json(chosen): Json<MoveView>,
) -> Result<Json<GameView>, ApiError> {
    let chosen = Move::try_from(chosen).map_err(|_| ApiError::IllegalMove)?;
    Ok(Json(state.play(id, chosen)?))
}

async fn analyse(
    State(state): State<Arc<AppState>>,
    Path(id): Path<u64>,
    Json(request): Json<SearchRequest>,
) -> Result<Json<AnalysisView>, ApiError> {
    let (_, analysis) = search(&state, id, request.simulations).await?;
    Ok(Json(analysis))
}

async fn ai_move(
    State(state): State<Arc<AppState>>,
    Path(id): Path<u64>,
    Json(request): Json<SearchRequest>,
) -> Result<Json<AiTurn>, ApiError> {
    let (best, analysis) = search(&state, id, request.simulations).await?;
    let game = state.play(id, best)?;
    Ok(Json(AiTurn {
        played: best.into(),
        analysis,
        game,
    }))
}

/// Searches game `id` off the async threads; returns the most visited move.
async fn search(
    state: &Arc<AppState>,
    id: u64,
    simulations: u32,
) -> Result<(Move, AnalysisView), ApiError> {
    let max = state.max_simulations();
    if !(1..=max).contains(&simulations) {
        return Err(ApiError::BadSimulations(max));
    }
    let game = state.game(id)?;
    if game.outcome().is_some() {
        return Err(ApiError::GameOver);
    }
    let seed = state.next_seed.fetch_add(1, Ordering::Relaxed);
    let searching = Arc::clone(state);
    let report =
        tokio::task::spawn_blocking(move || searching.searcher.search(&game, simulations, seed))
            .await
            .map_err(|_| ApiError::SearchFailed)?;
    let best = report.best_move().ok_or(ApiError::GameOver)?;
    Ok((best, AnalysisView::from(&report)))
}

fn clock_seed() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| {
            u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX)
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::PuctSearcher;
    use axum::body::Body;
    use axum::http::Request;
    use azul_mcts::Playout;
    use http_body_util::BodyExt;
    use serde_json::{Value, json};
    use tower::ServiceExt;

    fn app() -> Router {
        router(Arc::new(AppState::new(Box::new(PuctSearcher::new(
            Playout::random(0),
        )))))
    }

    async fn call(app: &Router, method: &str, uri: &str, body: Value) -> (StatusCode, Value) {
        let request = Request::builder()
            .method(method)
            .uri(uri)
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .expect("valid request");
        let response = app.clone().oneshot(request).await.expect("infallible");
        let status = response.status();
        let bytes = response
            .into_body()
            .collect()
            .await
            .expect("readable body")
            .to_bytes();
        let json = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
        (status, json)
    }

    #[tokio::test]
    async fn health_answers_ok() {
        let (status, _) = call(&app(), "GET", "/health", Value::Null).await;

        assert_eq!(status, StatusCode::OK);
    }

    #[tokio::test]
    async fn created_game_can_be_fetched() {
        let app = app();
        let (status, created) = call(&app, "POST", "/api/games", json!({"seed": 3})).await;
        assert_eq!(status, StatusCode::OK);

        let uri = format!("/api/games/{}", created["id"]);
        let (status, fetched) = call(&app, "GET", &uri, Value::Null).await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(fetched, created);
    }

    #[tokio::test]
    async fn position_is_the_engine_game() {
        let app = app();
        let (_, created) = call(&app, "POST", "/api/games", json!({"seed": 3})).await;

        let uri = format!("/api/games/{}/position", created["id"]);
        let (status, position) = call(&app, "GET", &uri, Value::Null).await;
        let mut position: Game = serde_json::from_value(position).expect("a game");
        let mut expected = Game::new(3);
        position.reseed(1);
        expected.reseed(1);

        assert_eq!(status, StatusCode::OK);
        assert_eq!(position, expected);
    }

    #[tokio::test]
    async fn games_survive_a_restart() {
        let dir = std::env::temp_dir().join(format!("azul-restart-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let start = || {
            let store = GameStore::open(&dir).expect("temporary directory");
            router(Arc::new(
                AppState::new(Box::new(PuctSearcher::new(Playout::random(0)))).with_store(store),
            ))
        };
        let before = start();
        let (_, created) = call(&before, "POST", "/api/games", json!({"seed": 3})).await;
        let ai = format!("/api/games/{}/ai", created["id"]);
        let (_, turn) = call(&before, "POST", &ai, json!({"simulations": 1})).await;

        let after = start();
        let uri = format!("/api/games/{}", created["id"]);
        let (status, fetched) = call(&after, "GET", &uri, Value::Null).await;
        let (_, next) = call(&after, "POST", "/api/games", json!({"seed": 4})).await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(fetched, turn["game"]);
        assert_eq!(
            next["id"],
            json!(created["id"].as_u64().expect("an id") + 1)
        );
    }

    #[tokio::test]
    async fn weights_are_handed_out_when_given() {
        let state = AppState::new(Box::new(PuctSearcher::new(Playout::random(0))));
        let without = router(Arc::new(state));
        let state = AppState::new(Box::new(PuctSearcher::new(Playout::random(0))));
        let with = router(Arc::new(state.with_weights(vec![1, 2, 3])));

        let missing = without
            .oneshot(
                Request::get("/api/model")
                    .body(Body::empty())
                    .expect("valid request"),
            )
            .await
            .expect("routes answer");
        let given = with
            .oneshot(
                Request::get("/api/model")
                    .body(Body::empty())
                    .expect("valid request"),
            )
            .await
            .expect("routes answer");

        assert_eq!(missing.status(), StatusCode::NOT_FOUND);
        assert_eq!(
            given
                .into_body()
                .collect()
                .await
                .expect("a body")
                .to_bytes()
                .as_ref(),
            [1, 2, 3]
        );
    }

    async fn table_weights(state: AppState) -> Vec<u8> {
        router(Arc::new(state))
            .oneshot(
                Request::get("/api/model/table")
                    .body(Body::empty())
                    .expect("valid request"),
            )
            .await
            .expect("routes answer")
            .into_body()
            .collect()
            .await
            .expect("a body")
            .to_bytes()
            .to_vec()
    }

    #[tokio::test]
    async fn table_weights_fall_back_to_the_two_player_ones() {
        let state = || {
            AppState::new(Box::new(PuctSearcher::new(Playout::random(0))))
                .with_weights(vec![1, 2, 3])
        };

        let own = table_weights(state().with_table_weights(vec![4, 5])).await;
        let fallback = table_weights(state()).await;

        assert_eq!(own, [4, 5]);
        assert_eq!(fallback, [1, 2, 3]);
    }

    #[tokio::test]
    async fn a_legal_move_passes_the_turn() {
        let app = app();
        let (_, created) = call(&app, "POST", "/api/games", json!({"seed": 4})).await;
        let chosen = created["legalMoves"][0].clone();

        let uri = format!("/api/games/{}/moves", created["id"]);
        let (status, game) = call(&app, "POST", &uri, chosen).await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(game["currentPlayer"], 1);
    }

    #[tokio::test]
    async fn an_illegal_move_is_a_conflict() {
        let app = app();
        let (_, created) = call(&app, "POST", "/api/games", json!({"seed": 5})).await;
        let uri = format!("/api/games/{}/moves", created["id"]);
        let (_, _) = call(&app, "POST", &uri, created["legalMoves"][0].clone()).await;

        let (status, _) = call(&app, "POST", &uri, created["legalMoves"][0].clone()).await;

        assert_eq!(status, StatusCode::CONFLICT);
    }

    #[tokio::test]
    async fn the_ai_plays_its_most_visited_move() {
        let app = app();
        let (_, created) = call(&app, "POST", "/api/games", json!({"seed": 6})).await;

        let uri = format!("/api/games/{}/ai", created["id"]);
        let (status, turn) = call(&app, "POST", &uri, json!({"simulations": 20})).await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(turn["played"], turn["analysis"]["moves"][0]["move"]);
        assert_eq!(turn["game"]["currentPlayer"], 1);
    }

    #[tokio::test]
    async fn analysis_leaves_the_game_unchanged() {
        let app = app();
        let (_, created) = call(&app, "POST", "/api/games", json!({"seed": 7})).await;
        let id = &created["id"];

        let uri = format!("/api/games/{id}/analysis");
        let (status, analysis) = call(&app, "POST", &uri, json!({"simulations": 20})).await;
        let (_, fetched) = call(&app, "GET", &format!("/api/games/{id}"), Value::Null).await;

        assert_eq!(status, StatusCode::OK);
        assert!(
            analysis["moves"]
                .as_array()
                .is_some_and(|moves| !moves.is_empty())
        );
        assert_eq!(fetched, created);
    }

    #[tokio::test]
    async fn zero_simulations_are_refused() {
        let app = app();
        let (_, created) = call(&app, "POST", "/api/games", json!({})).await;

        let uri = format!("/api/games/{}/ai", created["id"]);
        let (status, _) = call(&app, "POST", &uri, json!({"simulations": 0})).await;

        assert_eq!(status, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn simulations_above_the_limit_are_refused() {
        let state = AppState::new(Box::new(PuctSearcher::new(Playout::random(0))));
        let app = router(Arc::new(state.with_max_simulations(3)));
        let (_, created) = call(&app, "POST", "/api/games", json!({})).await;

        let uri = format!("/api/games/{}/ai", created["id"]);
        let (at_limit, _) = call(&app, "POST", &uri, json!({"simulations": 3})).await;
        let (above, _) = call(&app, "POST", &uri, json!({"simulations": 4})).await;

        assert_eq!(at_limit, StatusCode::OK);
        assert_eq!(above, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn an_unknown_game_is_not_found() {
        let (status, _) = call(&app(), "GET", "/api/games/99", Value::Null).await;

        assert_eq!(status, StatusCode::NOT_FOUND);
    }
}
