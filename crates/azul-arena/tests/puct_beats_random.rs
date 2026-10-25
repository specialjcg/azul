//! PUCT with sound values must beat random play, whatever the priors.

use azul_arena::{AgentSpec, play_match};
use azul_mcts::{Agent, GreedyPolicy, Horizon, Mcts, MctsAgent, Playout, SearchConfig, Selection};

const GAMES: u64 = 20;
const WORKERS: usize = 4;
const MINIMUM_WINS: u32 = 18;

fn puct_with_playouts(seed: u64) -> Box<dyn Agent> {
    let config = SearchConfig {
        iterations: 200,
        exploration: 1.5,
        selection: Selection::Puct,
        root_noise: None,
        ..SearchConfig::default()
    };
    let policy = GreedyPolicy::new(seed, GreedyPolicy::DEFAULT_EXPLORATION_RATE);
    let evaluator = Playout::new(policy, Horizon::Rounds(1));
    Box::new(MctsAgent::new(Mcts::new(config, evaluator, seed)))
}

#[test]
fn puct_with_playout_values_wins_almost_every_game_against_random() {
    let random = AgentSpec::Random.prepare().expect("no model to load");

    let result = play_match(
        puct_with_playouts,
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
