use std::str::FromStr;

use azul_mcts::{Agent, Mcts, MctsAgent, RandomAgent, RandomPlayout, SearchConfig};
use thiserror::Error;

/// Command-line description of an agent: `random` or `mcts:<iterations>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgentSpec {
    /// Uniformly random legal moves.
    Random,
    /// UCT search with random playouts.
    Mcts {
        /// Simulations per move.
        iterations: u32,
    },
}

/// An agent description that could not be parsed.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("unknown agent {0:?}, expected `random` or `mcts:<iterations>`")]
pub struct InvalidAgentSpec(String);

impl FromStr for AgentSpec {
    type Err = InvalidAgentSpec;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let invalid = || InvalidAgentSpec(text.to_owned());
        match text.split_once(':') {
            None if text == "random" => Ok(Self::Random),
            Some(("mcts", iterations)) => {
                let iterations = iterations.parse().map_err(|_| invalid())?;
                Ok(Self::Mcts { iterations })
            }
            _ => Err(invalid()),
        }
    }
}

impl AgentSpec {
    /// Builds the agent, its randomness determined by `seed`.
    #[must_use]
    pub fn build(self, seed: u64) -> Box<dyn Agent> {
        match self {
            Self::Random => Box::new(RandomAgent::new(seed)),
            Self::Mcts { iterations } => {
                let config = SearchConfig {
                    iterations,
                    ..SearchConfig::default()
                };
                Box::new(MctsAgent::new(Mcts::new(
                    config,
                    RandomPlayout::new(seed),
                    seed,
                )))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_random() {
        assert_eq!("random".parse(), Ok(AgentSpec::Random));
    }

    #[test]
    fn parses_mcts_with_iterations() {
        assert_eq!("mcts:500".parse(), Ok(AgentSpec::Mcts { iterations: 500 }));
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
