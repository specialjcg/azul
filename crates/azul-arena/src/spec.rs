use std::str::FromStr;

use azul_mcts::{
    Agent, Evaluator, GreedyPolicy, Horizon, Mcts, MctsAgent, Playout, RandomAgent, SearchConfig,
    UniformPolicy,
};
use thiserror::Error;

/// Share of random moves in greedy playouts.
const GREEDY_EXPLORATION_RATE: f64 = 0.1;

/// Move policy used inside playouts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolicyKind {
    /// Uniformly random moves.
    Uniform,
    /// Mostly greedy moves (see [`GreedyPolicy`]).
    Greedy,
}

/// How the search simulates beyond its tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlayoutSpec {
    /// Move policy.
    pub policy: PolicyKind,
    /// Where simulations stop.
    pub horizon: Horizon,
}

/// Command-line description of an agent:
/// `random` or `mcts:<iterations>[:<random|greedy>[:<rounds>]]`.
/// Without `<rounds>`, playouts go to the end of the game.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentSpec {
    /// Uniformly random legal moves.
    Random,
    /// UCT search.
    Mcts {
        /// Simulations per move.
        iterations: u32,
        /// Simulation beyond the tree.
        playout: PlayoutSpec,
    },
}

/// An agent description that could not be parsed.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error(
    "unknown agent {0:?}, expected `random` or `mcts:<iterations>[:<random|greedy>[:<rounds>]]`"
)]
pub struct InvalidAgentSpec(String);

impl FromStr for AgentSpec {
    type Err = InvalidAgentSpec;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let invalid = || InvalidAgentSpec(text.to_owned());
        match text.split_once(':') {
            None if text == "random" => Ok(Self::Random),
            Some(("mcts", settings)) => parse_mcts(settings).ok_or_else(invalid),
            _ => Err(invalid()),
        }
    }
}

/// Parses `<iterations>[:<random|greedy>[:<rounds>]]`.
fn parse_mcts(settings: &str) -> Option<AgentSpec> {
    let mut parts = settings.split(':');
    let iterations = parts.next()?.parse().ok()?;
    let policy = match parts.next() {
        None | Some("random") => PolicyKind::Uniform,
        Some("greedy") => PolicyKind::Greedy,
        Some(_) => return None,
    };
    let horizon = match parts.next() {
        None => Horizon::GameEnd,
        Some(rounds) => Horizon::Rounds(rounds.parse().ok()?),
    };
    if parts.next().is_some() {
        return None;
    }
    Some(AgentSpec::Mcts {
        iterations,
        playout: PlayoutSpec { policy, horizon },
    })
}

impl AgentSpec {
    /// Builds the agent, its randomness determined by `seed`.
    #[must_use]
    pub fn build(self, seed: u64) -> Box<dyn Agent> {
        let Self::Mcts {
            iterations,
            playout,
        } = self
        else {
            return Box::new(RandomAgent::new(seed));
        };
        let config = SearchConfig {
            iterations,
            ..SearchConfig::default()
        };
        match playout.policy {
            PolicyKind::Uniform => {
                let policy = UniformPolicy::new(seed);
                mcts_agent(config, Playout::new(policy, playout.horizon), seed)
            }
            PolicyKind::Greedy => {
                let policy = GreedyPolicy::new(seed, GREEDY_EXPLORATION_RATE);
                mcts_agent(config, Playout::new(policy, playout.horizon), seed)
            }
        }
    }
}

fn mcts_agent(
    config: SearchConfig,
    evaluator: impl Evaluator + 'static,
    seed: u64,
) -> Box<dyn Agent> {
    Box::new(MctsAgent::new(Mcts::new(config, evaluator, seed)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_random() {
        assert_eq!("random".parse(), Ok(AgentSpec::Random));
    }

    fn mcts(iterations: u32, policy: PolicyKind, horizon: Horizon) -> AgentSpec {
        AgentSpec::Mcts {
            iterations,
            playout: PlayoutSpec { policy, horizon },
        }
    }

    #[test]
    fn mcts_defaults_to_random_playouts_until_game_end() {
        assert_eq!(
            "mcts:500".parse(),
            Ok(mcts(500, PolicyKind::Uniform, Horizon::GameEnd))
        );
    }

    #[test]
    fn parses_greedy_playouts() {
        assert_eq!(
            "mcts:500:greedy".parse(),
            Ok(mcts(500, PolicyKind::Greedy, Horizon::GameEnd))
        );
    }

    #[test]
    fn parses_round_horizon() {
        assert_eq!(
            "mcts:50:random:2".parse(),
            Ok(mcts(50, PolicyKind::Uniform, Horizon::Rounds(2)))
        );
    }

    #[test]
    fn rejects_unknown_policy() {
        assert!("mcts:500:magic".parse::<AgentSpec>().is_err());
    }

    #[test]
    fn rejects_invalid_horizon() {
        assert!("mcts:500:greedy:far".parse::<AgentSpec>().is_err());
    }

    #[test]
    fn rejects_trailing_parts() {
        assert!("mcts:500:greedy:1:extra".parse::<AgentSpec>().is_err());
    }

    #[test]
    fn rejects_mcts_without_valid_iterations() {
        assert!("mcts:lots".parse::<AgentSpec>().is_err());
    }

    #[test]
    fn rejects_unknown_agent() {
        assert_eq!(
            "alphazero".parse::<AgentSpec>(),
            Err(InvalidAgentSpec("alphazero".to_owned()))
        );
    }
}
