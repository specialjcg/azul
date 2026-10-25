//! Accounts of eigenplay.com: the server only checks the JWT that the
//! eigenplay login (Take It Easy) signs, read from the cookie it sets for
//! every eigenplay site or from an `Authorization: Bearer` header.

use std::sync::Arc;

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use jsonwebtoken::{Algorithm, DecodingKey, Validation, decode};
use serde::{Deserialize, Serialize};

use crate::api::AppState;

/// Cookie holding the session, shared by the eigenplay sites.
pub const SESSION_COOKIE: &str = "eigenplay_session";

/// A logged-in player.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Account {
    /// Identifier of the account at eigenplay.
    #[serde(skip)]
    pub id: String,
    /// Name shown to the other players.
    pub username: String,
}

/// What the JWT of eigenplay says; its other claims are not needed.
#[derive(Debug, Deserialize)]
struct Claims {
    sub: String,
    username: String,
}

/// Checks the tokens signed with the secret shared with eigenplay.
#[derive(Clone)]
pub struct Authenticator {
    key: DecodingKey,
    cookie_domain: Option<String>,
}

impl std::fmt::Debug for Authenticator {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Authenticator")
            .field("cookie_domain", &self.cookie_domain)
            .finish_non_exhaustive()
    }
}

impl Authenticator {
    /// Tokens signed with `secret`; the session cookie is cleared for
    /// `cookie_domain` (the current host when `None`).
    #[must_use]
    pub fn new(secret: &[u8], cookie_domain: Option<String>) -> Self {
        Self {
            key: DecodingKey::from_secret(secret),
            cookie_domain,
        }
    }

    /// The account whose valid, unexpired token `headers` carry, `None`
    /// for a guest.
    #[must_use]
    pub fn account(&self, headers: &HeaderMap) -> Option<Account> {
        let token = bearer_token(headers).or_else(|| cookie_token(headers))?;
        let claims = decode::<Claims>(token, &self.key, &Validation::new(Algorithm::HS256))
            .ok()?
            .claims;
        Some(Account {
            id: claims.sub,
            username: claims.username,
        })
    }

    /// `Set-Cookie` value ending the session on every eigenplay site.
    fn cleared_cookie(&self) -> String {
        let mut cookie =
            format!("{SESSION_COOKIE}=; Path=/; HttpOnly; Secure; SameSite=Lax; Max-Age=0");
        if let Some(domain) = &self.cookie_domain {
            cookie.push_str("; Domain=");
            cookie.push_str(domain);
        }
        cookie
    }
}

fn bearer_token(headers: &HeaderMap) -> Option<&str> {
    headers
        .get(header::AUTHORIZATION)?
        .to_str()
        .ok()?
        .strip_prefix("Bearer ")
}

fn cookie_token(headers: &HeaderMap) -> Option<&str> {
    headers
        .get_all(header::COOKIE)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|cookies| cookies.split(';'))
        .find_map(|cookie| {
            cookie
                .trim()
                .strip_prefix(SESSION_COOKIE)?
                .strip_prefix('=')
        })
        .filter(|token| !token.is_empty())
}

/// `/api/me` and `/api/logout`.
pub fn routes() -> Router<Arc<AppState>> {
    Router::new()
        .route("/api/me", get(show_account))
        .route("/api/logout", post(logout))
}

async fn show_account(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    match state.account(&headers) {
        Some(account) => Json(account).into_response(),
        None => StatusCode::UNAUTHORIZED.into_response(),
    }
}

async fn logout(State(state): State<Arc<AppState>>) -> Response {
    match state.authenticator() {
        Some(authenticator) => (
            [(header::SET_COOKIE, authenticator.cleared_cookie())],
            StatusCode::NO_CONTENT,
        )
            .into_response(),
        None => StatusCode::NO_CONTENT.into_response(),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use axum::http::HeaderValue;
    use jsonwebtoken::{EncodingKey, Header, encode};

    use super::*;

    pub(crate) const SECRET: &[u8] = b"shared-with-eigenplay";

    /// Seconds since the epoch, for token lifetimes.
    fn now() -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock after 1970")
            .as_secs()
    }

    /// Token like the ones of eigenplay, valid for `lifetime` seconds
    /// (expired when negative).
    pub(crate) fn token(secret: &[u8], username: &str, lifetime: i64) -> String {
        let issued = now();
        let claims = serde_json::json!({
            "sub": format!("id-{username}"),
            "email": format!("{username}@example.com"),
            "username": username,
            "iat": issued,
            "exp": issued.saturating_add_signed(lifetime),
        });
        encode(
            &Header::default(),
            &claims,
            &EncodingKey::from_secret(secret),
        )
        .expect("token")
    }

    fn authenticator() -> Authenticator {
        Authenticator::new(SECRET, Some(".eigenplay.com".to_owned()))
    }

    fn with_cookie(cookie: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(
            header::COOKIE,
            HeaderValue::from_str(cookie).expect("ascii"),
        );
        headers
    }

    #[test]
    fn the_session_cookie_names_the_account() {
        let cookie = format!(
            "theme=dark; {SESSION_COOKIE}={}",
            token(SECRET, "ann", 3600)
        );

        let account = authenticator().account(&with_cookie(&cookie));

        assert_eq!(
            account,
            Some(Account {
                id: "id-ann".to_owned(),
                username: "ann".to_owned()
            })
        );
    }

    #[test]
    fn a_bearer_token_names_the_account() {
        let mut headers = HeaderMap::new();
        let bearer = format!("Bearer {}", token(SECRET, "bob", 3600));
        headers.insert(
            header::AUTHORIZATION,
            HeaderValue::from_str(&bearer).expect("ascii"),
        );

        let account = authenticator().account(&headers);

        assert_eq!(
            account.map(|account| account.username),
            Some("bob".to_owned())
        );
    }

    #[test]
    fn an_expired_token_is_a_guest() {
        let cookie = format!("{SESSION_COOKIE}={}", token(SECRET, "ann", -3600));

        assert_eq!(authenticator().account(&with_cookie(&cookie)), None);
    }

    #[test]
    fn a_token_signed_with_another_secret_is_a_guest() {
        let cookie = format!("{SESSION_COOKIE}={}", token(b"forged", "ann", 3600));

        assert_eq!(authenticator().account(&with_cookie(&cookie)), None);
    }

    #[test]
    fn no_token_is_a_guest() {
        assert_eq!(authenticator().account(&HeaderMap::new()), None);
        assert_eq!(authenticator().account(&with_cookie("theme=dark")), None);
    }

    fn app(authenticator: Option<Authenticator>) -> Router {
        let searcher = Box::new(crate::search::PuctSearcher::new(
            azul_mcts::Playout::random(0),
        ));
        let state = AppState::new(searcher);
        let state = match authenticator {
            Some(authenticator) => state.with_authenticator(authenticator),
            None => state,
        };
        crate::api::router(Arc::new(state))
    }

    /// Status and JSON body of `method uri`, sent with `cookie`.
    async fn call(
        app: &Router,
        method: &str,
        uri: &str,
        cookie: &str,
        body: serde_json::Value,
    ) -> (StatusCode, serde_json::Value) {
        use http_body_util::BodyExt;
        use tower::ServiceExt;

        let request = axum::http::Request::builder()
            .method(method)
            .uri(uri)
            .header("content-type", "application/json")
            .header(header::COOKIE, cookie)
            .body(axum::body::Body::from(body.to_string()))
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
            serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null),
        )
    }

    fn session_cookie(username: &str) -> String {
        format!("{SESSION_COOKIE}={}", token(SECRET, username, 3600))
    }

    #[tokio::test]
    async fn me_names_the_logged_in_player() {
        let app = app(Some(authenticator()));

        let (status, body) = call(
            &app,
            "GET",
            "/api/me",
            &session_cookie("ann"),
            serde_json::Value::Null,
        )
        .await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, serde_json::json!({"username": "ann"}));
    }

    #[tokio::test]
    async fn me_refuses_a_guest() {
        let app = app(Some(authenticator()));

        let (status, _) = call(
            &app,
            "GET",
            "/api/me",
            "theme=dark",
            serde_json::Value::Null,
        )
        .await;

        assert_eq!(status, StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn without_a_secret_everyone_is_a_guest() {
        let app = app(None);

        let (status, _) = call(
            &app,
            "GET",
            "/api/me",
            &session_cookie("ann"),
            serde_json::Value::Null,
        )
        .await;

        assert_eq!(status, StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn the_seats_of_logged_in_players_show_their_names() {
        let app = app(Some(authenticator()));
        let seats = serde_json::json!({"seats": ["human", "human"]});
        let (_, grant) = call(&app, "POST", "/api/sessions", &session_cookie("ann"), seats).await;
        let code = grant["code"].as_str().expect("code");

        let join = format!("/api/sessions/{code}/join");
        let (_, joined) = call(
            &app,
            "POST",
            &join,
            &session_cookie("bob"),
            serde_json::Value::Null,
        )
        .await;

        let names: Vec<_> = joined["session"]["seats"]
            .as_array()
            .expect("seats")
            .iter()
            .map(|seat| seat["name"].clone())
            .collect();
        assert_eq!(names, [serde_json::json!("ann"), serde_json::json!("bob")]);
    }

    #[test]
    fn logout_clears_the_cookie_of_every_eigenplay_site() {
        let cookie = authenticator().cleared_cookie();

        assert!(cookie.starts_with(&format!("{SESSION_COOKIE}=;")));
        assert!(cookie.contains("Max-Age=0"));
        assert!(cookie.ends_with("; Domain=.eigenplay.com"));
    }
}
