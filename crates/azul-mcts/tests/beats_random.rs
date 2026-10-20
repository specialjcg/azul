//! The search must clearly beat random play.

use azul_engine::{Game, Outcome, PlayerId};
use azul_mcts::{Agent, Mcts, MctsAgent, RandomAgent, RandomPlayout, SearchConfig};

const GAMES: u64 = 20;
const MINIMUM_WINS: usize = 18;

/// Plays one game; `seats[0]` moves first.
fn play(seats: [&mut dyn Agent; 2], seed: u64) -> Outcome {
    let mut game = Game::new(seed);
    let [first, second] = seats;
    while game.outcome().is_none() {
        let agent: &mut dyn Agent = match game.current_player() {
            PlayerId::First => first,
            PlayerId::Second => second,
        };
        let chosen = agent.choose(&game).expect("game is not over");
        game.play(chosen).expect("agents play legal moves");
    }
    game.outcome().expect("loop ends when the game is over")
}

#[test]
fn mcts_wins_almost_every_game_against_random() {
    let config = SearchConfig {
        iterations: 200,
        ..SearchConfig::default()
    };
    let wins = (0..GAMES)
        .filter(|&seed| {
            let mut searcher = MctsAgent::new(Mcts::new(config, RandomPlayout::new(seed), seed));
            let mut random = RandomAgent::new(seed);
            // Alternate seats so the first-player advantage cancels out.
            let (searcher_seat, outcome) = if seed % 2 == 0 {
                (PlayerId::First, play([&mut searcher, &mut random], seed))
            } else {
                (PlayerId::Second, play([&mut random, &mut searcher], seed))
            };
            outcome == Outcome::Winner(searcher_seat)
        })
        .count();

    assert!(wins >= MINIMUM_WINS, "won {wins} of {GAMES}");
}
