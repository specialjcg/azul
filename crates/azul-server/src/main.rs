//! `azul-server <model> [port] [static dir]`: plays against the network on
//! `http://localhost:<port>` (8080 and `frontend/dist` by default). The
//! `AZUL_MAX_SIMULATIONS` variable lowers the simulations one request may ask
//! for, for small machines; `AZUL_TABLE_MODEL` names another network for
//! games of three or four players; `AZUL_GAMES_DIR` names a directory to keep games
//! in, so that they survive a restart. Browsers download the network from `/api/model`
//! to search on their own. With `JWT_SECRET`, the secret of the eigenplay login,
//! players logged in there are named; `AUTH_COOKIE_DOMAIN` is the domain its
//! session cookie is cleared for at logout.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use azul_nn::{ModelConfig, NetworkEvaluator, default_device};
use azul_server::{
    AppState, Authenticator, BySeats, GameStore, MAX_SIMULATIONS, PuctSearcher, Searcher, app,
};

const DEFAULT_PORT: u16 = 8080;
const DEFAULT_STATIC_DIR: &str = "frontend/dist";

#[tokio::main]
async fn main() -> Result<()> {
    let mut arguments = std::env::args().skip(1);
    let model = PathBuf::from(
        arguments
            .next()
            .context("usage: azul-server <model> [port] [static dir]")?,
    );
    let port = arguments
        .next()
        .map(|port| port.parse::<u16>())
        .transpose()
        .context("port must be a number")?
        .unwrap_or(DEFAULT_PORT);
    let static_dir = PathBuf::from(
        arguments
            .next()
            .unwrap_or_else(|| DEFAULT_STATIC_DIR.to_owned()),
    );

    let max_simulations = std::env::var("AZUL_MAX_SIMULATIONS")
        .ok()
        .map(|max| max.parse::<u32>())
        .transpose()
        .context("AZUL_MAX_SIMULATIONS must be a number")?
        .unwrap_or(MAX_SIMULATIONS);

    let (weights, searcher) = network(&model)?;
    let mut state = if let Some(table_model) = std::env::var_os("AZUL_TABLE_MODEL") {
        let (table_weights, table_searcher) = network(Path::new(&table_model))?;
        AppState::new(Box::new(BySeats::new(searcher, table_searcher)))
            .with_table_weights(table_weights)
    } else {
        AppState::new(searcher)
    }
    .with_max_simulations(max_simulations)
    .with_weights(weights);
    if let Some(dir) = std::env::var_os("AZUL_GAMES_DIR") {
        let dir = PathBuf::from(dir);
        let store =
            GameStore::open(&dir).with_context(|| format!("cannot open {}", dir.display()))?;
        state = state.with_store(store);
    }
    if let Some(secret) = std::env::var("JWT_SECRET")
        .ok()
        .filter(|secret| !secret.is_empty())
    {
        let cookie_domain = std::env::var("AUTH_COOKIE_DOMAIN")
            .ok()
            .filter(|domain| !domain.is_empty());
        state = state.with_authenticator(Authenticator::new(secret.as_bytes(), cookie_domain));
    } else {
        println!("JWT_SECRET unset: every player is a guest");
    }
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port))
        .await
        .with_context(|| format!("cannot listen on port {port}"))?;
    println!("Azul on http://localhost:{port}");
    axum::serve(listener, app(state, &static_dir)).await?;
    Ok(())
}

/// The weights in `model` and a searcher guided by them.
fn network(model: &Path) -> Result<(Vec<u8>, Box<dyn Searcher>)> {
    let weights =
        std::fs::read(model).with_context(|| format!("cannot read {}", model.display()))?;
    let evaluator =
        NetworkEvaluator::from_bytes(weights.clone(), ModelConfig::default(), default_device())?;
    Ok((weights, Box::new(PuctSearcher::new(evaluator))))
}
