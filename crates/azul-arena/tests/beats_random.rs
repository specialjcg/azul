//! The search must clearly beat random play.

use azul_arena::{AgentSpec, PlayoutSpec, PolicyKind, play_match};
use azul_mcts::Horizon;

const GAMES: u64 = 20;
const MINIMUM_WINS: u32 = 18;

#[test]
fn mcts_wins_almost_every_game_against_random() {
    let searcher = AgentSpec::Mcts {
        iterations: 200,
        playout: PlayoutSpec {
            policy: PolicyKind::Uniform,
            horizon: Horizon::GameEnd,
        },
    };

    let result = play_match(
        |seed| searcher.build(seed),
        |seed| AgentSpec::Random.build(seed),
        GAMES,
    );

    assert!(
        result.contender_wins >= MINIMUM_WINS,
        "won {} of {GAMES}",
        result.contender_wins
    );
}
