//! The search must clearly beat random play.

use azul_arena::{AgentSpec, PlayoutSpec, PolicyKind, play_match};
use azul_mcts::{Horizon, Rivalry};

const GAMES: u64 = 20;
const WORKERS: usize = 4;
const MINIMUM_WINS: u32 = 18;

#[test]
fn mcts_wins_almost_every_game_against_random() {
    let searcher = AgentSpec::Mcts {
        iterations: 200,
        playout: PlayoutSpec {
            policy: PolicyKind::Uniform,
            horizon: Horizon::GameEnd,
        },
        rivalry: Rivalry::MaxN,
    }
    .prepare()
    .expect("no model to load");
    let random = AgentSpec::Random.prepare().expect("no model to load");

    let result = play_match(
        |seed| searcher.build(seed),
        |seed| random.build(seed),
        GAMES,
        WORKERS,
    );

    assert!(
        result.contender_wins >= MINIMUM_WINS,
        "won {} of {GAMES}",
        result.contender_wins
    );
}
