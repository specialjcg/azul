//! Routes of the network sessions. A seat is held through the token given
//! when creating or joining, sent back in the `X-Seat-Token` header.

use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use azul_engine::{Game, Move};
use azul_mcts::{GreedyPolicy, Horizon, Mcts, Playout, SearchConfig};
use serde::{Deserialize, Serialize};

use crate::api::AppState;
use crate::session::{SeatKind, Session, SessionError, SessionView};
use crate::view::MoveView;

/// Header carrying the seat token.
pub const SEAT_TOKEN_HEADER: &str = "x-seat-token";

/// AI simulations when the creator names none, within the state's limit.
pub const DEFAULT_SIMULATIONS: u32 = 200;

/// Letters of session codes, without the look-alikes 0, O, 1 and I.
const CODE_ALPHABET: &[u8] = b"ABCDEFGHJKLMNPQRSTUVWXYZ23456789";
const CODE_LENGTH: usize = 6;

/// How often idle sessions are dropped.
const PURGE_PERIOD: Duration = Duration::from_secs(60);

/// Body of `POST /api/sessions`.
#[derive(Debug, Deserialize)]
pub struct NewSession {
    /// Seats in playing order.
    pub seats: Vec<SeatKind>,
    /// Simulations of the AI's searches.
    pub simulations: Option<u32>,
}

/// Answer of the routes giving a seat.
#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SeatGrant {
    /// Code to share with the other players.
    pub code: String,
    /// The seat given, in playing order.
    pub seat: usize,
    /// Secret to send in the `X-Seat-Token` header.
    pub token: String,
    /// The session after joining.
    pub session: SessionView,
}

/// Why a session request failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SessionApiError {
    /// No session has this code.
    #[error("unknown session")]
    UnknownSession,
    /// The `X-Seat-Token` header is missing.
    #[error("missing seat token")]
    MissingToken,
    /// Simulations outside `1..=<limit>`.
    #[error("simulations must be between 1 and {0}")]
    BadSimulations(u32),
    /// The session refused the request.
    #[error(transparent)]
    Session(#[from] SessionError),
}

impl IntoResponse for SessionApiError {
    fn into_response(self) -> Response {
        let status = match self {
            Self::UnknownSession => StatusCode::NOT_FOUND,
            Self::MissingToken | Self::Session(SessionError::UnknownToken) => StatusCode::FORBIDDEN,
            Self::BadSimulations(_) | Self::Session(SessionError::BadSeats) => {
                StatusCode::BAD_REQUEST
            }
            Self::Session(
                SessionError::NoFreeSeat
                | SessionError::NotStarted
                | SessionError::NotYourTurn
                | SessionError::IllegalMove,
            ) => StatusCode::CONFLICT,
        };
        (status, self.to_string()).into_response()
    }
}

/// The `/api/sessions` routes over `state`.
pub fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/sessions", post(create_session))
        .route("/api/sessions/{code}", get(show_session))
        .route("/api/sessions/{code}/join", post(join_session))
        .route("/api/sessions/{code}/ready", post(ready))
        .route("/api/sessions/{code}/moves", post(play_move))
        .route("/api/sessions/{code}/restart", post(restart))
}

/// Drops idle sessions every [`PURGE_PERIOD`], for as long as the runtime.
pub fn spawn_purge(state: Arc<AppState>) {
    tokio::spawn(async move {
        let mut ticks = tokio::time::interval(PURGE_PERIOD);
        loop {
            ticks.tick().await;
            let now = Instant::now();
            state
                .lock_sessions()
                .retain(|_, session| !session.is_idle(now));
        }
    });
}

async fn create_session(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(request): Json<NewSession>,
) -> Result<Json<SeatGrant>, SessionApiError> {
    let max = state.max_simulations();
    let simulations = request.simulations.unwrap_or(DEFAULT_SIMULATIONS.min(max));
    if !(1..=max).contains(&simulations) {
        return Err(SessionApiError::BadSimulations(max));
    }
    let token = random_token();
    let account = state.account(&headers);
    let (session, seat) = Session::new(
        &request.seats,
        simulations,
        token.clone(),
        account,
        Instant::now(),
    )?;
    let view = session.view();
    let mut sessions = state.lock_sessions();
    let code = loop {
        let code = random_code();
        if !sessions.contains_key(&code) {
            break code;
        }
    };
    sessions.insert(code.clone(), session);
    Ok(Json(SeatGrant {
        code,
        seat,
        token,
        session: view,
    }))
}

async fn show_session(
    State(state): State<Arc<AppState>>,
    Path(code): Path<String>,
) -> Result<Json<SessionView>, SessionApiError> {
    with_session(&state, &code, |session| Ok(session.view())).map(Json)
}

async fn join_session(
    State(state): State<Arc<AppState>>,
    Path(code): Path<String>,
    headers: HeaderMap,
) -> Result<Json<SeatGrant>, SessionApiError> {
    let token = random_token();
    let account = state.account(&headers);
    let (seat, session) = with_session(&state, &code, |session| {
        let seat = session.join(token.clone(), account, Instant::now())?;
        Ok((seat, session.view()))
    })?;
    Ok(Json(SeatGrant {
        code,
        seat,
        token,
        session,
    }))
}

async fn ready(
    State(state): State<Arc<AppState>>,
    Path(code): Path<String>,
    headers: HeaderMap,
) -> Result<Json<SessionView>, SessionApiError> {
    let token = seat_token(&headers)?;
    let seed = state.fresh_seed();
    let view = with_session(&state, &code, |session| {
        session.ready(token, seed, Instant::now())?;
        Ok(session.view())
    })?;
    spawn_ai(&state, code);
    Ok(Json(view))
}

async fn play_move(
    State(state): State<Arc<AppState>>,
    Path(code): Path<String>,
    headers: HeaderMap,
    Json(chosen): Json<MoveView>,
) -> Result<Json<SessionView>, SessionApiError> {
    let token = seat_token(&headers)?;
    let chosen = Move::try_from(chosen).map_err(|_| SessionError::IllegalMove)?;
    let view = with_session(&state, &code, |session| {
        session.play(token, chosen, Instant::now())?;
        Ok(session.view())
    })?;
    spawn_ai(&state, code);
    Ok(Json(view))
}

async fn restart(
    State(state): State<Arc<AppState>>,
    Path(code): Path<String>,
    headers: HeaderMap,
) -> Result<Json<SessionView>, SessionApiError> {
    let token = seat_token(&headers)?;
    let seed = state.fresh_seed();
    let view = with_session(&state, &code, |session| {
        session.restart(token, seed, Instant::now())?;
        Ok(session.view())
    })?;
    spawn_ai(&state, code);
    Ok(Json(view))
}

/// Runs `action` on session `code` under the lock.
fn with_session<T>(
    state: &AppState,
    code: &str,
    action: impl FnOnce(&mut Session) -> Result<T, SessionApiError>,
) -> Result<T, SessionApiError> {
    let mut sessions = state.lock_sessions();
    let session = sessions
        .get_mut(code)
        .ok_or(SessionApiError::UnknownSession)?;
    action(session)
}

/// Plays the AI's moves of session `code` in the background, for as long
/// as one of its seats is to move. The network knows two-player games only;
/// with more players the AI searches with greedy playouts.
fn spawn_ai(state: &Arc<AppState>, code: String) {
    let state = Arc::clone(state);
    tokio::spawn(async move {
        loop {
            let Some((job, simulations)) = state
                .lock_sessions()
                .get(&code)
                .and_then(|session| session.ai_job().map(|job| (job, session.simulations())))
            else {
                return;
            };
            let seed = state.fresh_seed();
            let searching = Arc::clone(&state);
            let game = job.game.clone();
            let Ok(Some(best)) = tokio::task::spawn_blocking(move || {
                if game.player_count() == 2 {
                    searching
                        .searcher
                        .search(&game, simulations, seed)
                        .best_move()
                } else {
                    table_move(&game, searching.table_simulations, seed)
                }
            })
            .await
            else {
                return;
            };
            let played = state
                .lock_sessions()
                .get_mut(&code)
                .is_some_and(|session| session.play_ai(job.version, best, Instant::now()));
            if !played {
                return;
            }
        }
    });
}

/// Best move of a search of `simulations` whose playouts go one round
/// deep, `None` once the game is over.
fn table_move(game: &Game, simulations: u32, seed: u64) -> Option<Move> {
    let config = SearchConfig {
        iterations: simulations,
        ..SearchConfig::default()
    };
    let policy = GreedyPolicy::new(seed, GreedyPolicy::DEFAULT_EXPLORATION_RATE);
    let playout = Playout::new(policy, Horizon::Rounds(1));
    Mcts::new(config, playout, seed).search(game).best_move()
}

fn seat_token(headers: &HeaderMap) -> Result<&str, SessionApiError> {
    headers
        .get(SEAT_TOKEN_HEADER)
        .and_then(|value| value.to_str().ok())
        .ok_or(SessionApiError::MissingToken)
}

/// 128 random bits from the system, in hexadecimal.
fn random_token() -> String {
    let mut bytes = [0_u8; 16];
    getrandom::fill(&mut bytes).expect("system randomness");
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn random_code() -> String {
    let mut bytes = [0_u8; CODE_LENGTH];
    getrandom::fill(&mut bytes).expect("system randomness");
    bytes
        .iter()
        .map(|&byte| char::from(CODE_ALPHABET[usize::from(byte) % CODE_ALPHABET.len()]))
        .collect()
}

#[cfg(test)]
mod tests {
    use axum::body::Body;
    use axum::http::Request;
    use azul_mcts::Playout;
    use http_body_util::BodyExt;
    use serde_json::{Value, json};
    use tower::ServiceExt;

    use super::*;
    use crate::api::router;
    use crate::search::PuctSearcher;

    /// Searches kept small for debug builds.
    const TEST_TABLE_SIMULATIONS: u32 = 20;

    fn app() -> Router {
        let searcher = Box::new(PuctSearcher::new(Playout::random(0)));
        let state = AppState::new(searcher).with_table_simulations(TEST_TABLE_SIMULATIONS);
        router(Arc::new(state))
    }

    #[test]
    fn table_move_is_legal_in_a_three_player_game() {
        let game = Game::with_players(3, 1).expect("valid player count");

        let best = table_move(&game, TEST_TABLE_SIMULATIONS, 2).expect("game is not over");

        assert!(game.legal_moves().contains(&best));
    }

    async fn call(
        app: &Router,
        method: &str,
        uri: &str,
        token: Option<&Value>,
        body: Value,
    ) -> (StatusCode, Value) {
        let mut request = Request::builder()
            .method(method)
            .uri(uri)
            .header("content-type", "application/json");
        if let Some(token) = token.and_then(Value::as_str) {
            request = request.header(SEAT_TOKEN_HEADER, token);
        }
        let request = request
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
        (
            status,
            serde_json::from_slice(&bytes).unwrap_or(Value::Null),
        )
    }

    async fn create(app: &Router, seats: Value) -> Value {
        let body = json!({"seats": seats, "simulations": 10});
        let (status, grant) = call(app, "POST", "/api/sessions", None, body).await;
        assert_eq!(status, StatusCode::OK);
        grant
    }

    /// Session of two humans, both ready; their grants.
    async fn started(app: &Router) -> (Value, Value) {
        let host = create(app, json!(["human", "human"])).await;
        let code = host["code"].as_str().expect("a code").to_owned();
        let join = format!("/api/sessions/{code}/join");
        let (_, guest) = call(app, "POST", &join, None, Value::Null).await;
        let ready = format!("/api/sessions/{code}/ready");
        for grant in [&host, &guest] {
            let (status, _) = call(app, "POST", &ready, Some(&grant["token"]), Value::Null).await;
            assert_eq!(status, StatusCode::OK);
        }
        (host, guest)
    }

    #[tokio::test]
    async fn codes_avoid_look_alike_letters() {
        let grant = create(&app(), json!(["human", "ai"])).await;

        let code = grant["code"].as_str().expect("a code");
        assert_eq!(code.len(), CODE_LENGTH);
        assert!(code.bytes().all(|letter| CODE_ALPHABET.contains(&letter)));
    }

    #[tokio::test]
    async fn a_taken_seat_cannot_be_joined() {
        let app = app();
        let grant = create(&app, json!(["human", "ai"])).await;

        let uri = format!(
            "/api/sessions/{}/join",
            grant["code"].as_str().expect("code")
        );
        let (status, _) = call(&app, "POST", &uri, None, Value::Null).await;

        assert_eq!(status, StatusCode::CONFLICT);
    }

    #[tokio::test]
    async fn moves_need_the_seat_to_move() {
        let app = app();
        let (host, guest) = started(&app).await;
        let code = host["code"].as_str().expect("code");
        let uri = format!("/api/sessions/{code}/moves");
        let (_, session) = call(
            &app,
            "GET",
            &format!("/api/sessions/{code}"),
            None,
            Value::Null,
        )
        .await;
        let chosen = session["game"]["legalMoves"][0].clone();

        let (out_of_turn, _) =
            call(&app, "POST", &uri, Some(&guest["token"]), chosen.clone()).await;
        let (no_token, _) = call(&app, "POST", &uri, None, chosen.clone()).await;
        let (in_turn, after) = call(&app, "POST", &uri, Some(&host["token"]), chosen).await;

        assert_eq!(out_of_turn, StatusCode::CONFLICT);
        assert_eq!(no_token, StatusCode::FORBIDDEN);
        assert_eq!(in_turn, StatusCode::OK);
        assert!(after["version"].as_u64() > session["version"].as_u64());
    }

    #[tokio::test]
    async fn the_ai_answers_on_its_own() {
        let app = app();
        let grant = create(&app, json!(["ai", "human"])).await;
        let code = grant["code"].as_str().expect("code");
        let ready = format!("/api/sessions/{code}/ready");
        call(&app, "POST", &ready, Some(&grant["token"]), Value::Null).await;

        let show = format!("/api/sessions/{code}");
        for _ in 0..200 {
            let (_, session) = call(&app, "GET", &show, None, Value::Null).await;
            if session["game"]["currentPlayer"] == 1 {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("the AI never played");
    }

    #[tokio::test]
    async fn ais_of_a_four_player_session_play_until_the_human_turn() {
        let app = app();
        let grant = create(&app, json!(["ai", "ai", "human", "ai"])).await;
        let code = grant["code"].as_str().expect("code");
        let ready = format!("/api/sessions/{code}/ready");
        call(&app, "POST", &ready, Some(&grant["token"]), Value::Null).await;

        let show = format!("/api/sessions/{code}");
        for _ in 0..200 {
            let (_, session) = call(&app, "GET", &show, None, Value::Null).await;
            if session["game"]["currentPlayer"] == 2 {
                assert_eq!(
                    session["game"]["factories"].as_array().map(Vec::len),
                    Some(9)
                );
                assert_eq!(session["game"]["players"].as_array().map(Vec::len), Some(4));
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("the AIs never played");
    }

    #[tokio::test]
    async fn bad_sessions_are_refused() {
        let app = app();
        let body = json!({"seats": ["ai", "ai"]});
        let (two_ais, _) = call(&app, "POST", "/api/sessions", None, body).await;
        let body = json!({"seats": ["human", "ai"], "simulations": 0});
        let (no_simulation, _) = call(&app, "POST", "/api/sessions", None, body).await;
        let (unknown, _) = call(&app, "GET", "/api/sessions/NOPE42", None, Value::Null).await;

        assert_eq!(two_ais, StatusCode::BAD_REQUEST);
        assert_eq!(no_simulation, StatusCode::BAD_REQUEST);
        assert_eq!(unknown, StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn the_default_simulations_respect_the_limit() {
        let state = AppState::new(Box::new(PuctSearcher::new(Playout::random(0))));
        let app = router(Arc::new(state.with_max_simulations(3)));
        let body = json!({"seats": ["human", "ai"]});
        let (default, _) = call(&app, "POST", "/api/sessions", None, body).await;
        let body = json!({"seats": ["human", "ai"], "simulations": 4});
        let (above, _) = call(&app, "POST", "/api/sessions", None, body).await;

        assert_eq!(default, StatusCode::OK);
        assert_eq!(above, StatusCode::BAD_REQUEST);
    }
}
