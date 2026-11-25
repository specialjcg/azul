use std::path::PathBuf;
use std::str::FromStr;

use anyhow::Result;
use azul_mcts::{
    Agent, Evaluator, GreedyPolicy, Horizon, Mcts, MctsAgent, Playout, PolicyAgent, RandomAgent,
    Rivalry, SearchConfig, UniformPolicy,
};
use azul_nn::{ModelConfig, NetworkEvaluator, default_device};
use thiserror::Error;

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

/// Command-line description of an agent: `random`, `greedy`,
/// `mcts:<iterations>[:<random|greedy>[:<rounds>[:<maxn|paranoid>]]]` or
/// `puct:<iterations>:<model-file>`, or `puctb:` for the same search with
/// [`azul_prior_bonus::bonus`] added to the network's move logits, or
/// `puctd:` with [`deny_black`] added instead. Without
/// `<rounds>`, playouts go to the end of the game.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AgentSpec {
    /// Uniformly random legal moves.
    Random,
    /// The move that scores best right away, without searching.
    Greedy,
    /// UCT search with playouts.
    Mcts {
        /// Simulations per move.
        iterations: u32,
        /// Simulation beyond the tree.
        playout: PlayoutSpec,
        /// Goal assumed of the other players.
        rivalry: Rivalry,
    },
    /// PUCT search guided by a trained network.
    Puct {
        /// Simulations per move.
        iterations: u32,
        /// Weights saved by `azul-train`.
        model: PathBuf,
        /// What shifts the move logits before their softmax.
        logit_bonus: LogitBonusKind,
    },
}

/// What a `puct` agent adds to its network's move logits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogitBonusKind {
    /// Nothing: the network as trained.
    None,
    /// [`azul_prior_bonus::bonus`] (`puctb`).
    Prior,
    /// [`deny_black`] (`puctd`): favours taking black tiles, to test
    /// whether denying the network its favourite color costs it games.
    DenyBlack,
}

/// Logits added to moves taking black tiles, from `AZUL_DENY_BLACK`.
const DEFAULT_DENY_BLACK: f32 = 1.0;

/// Bonus of [`LogitBonusKind::DenyBlack`]: `AZUL_DENY_BLACK` logits (1 by
/// default) on every move taking black tiles, none on the others.
fn deny_black(_game: &azul_engine::Game, moves: &[azul_engine::Move]) -> Vec<f32> {
    static STRENGTH: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    let strength = *STRENGTH.get_or_init(|| {
        std::env::var("AZUL_DENY_BLACK")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(DEFAULT_DENY_BLACK)
    });
    moves
        .iter()
        .map(|chosen| {
            if chosen.color == azul_engine::Color::Black {
                strength
            } else {
                0.0
            }
        })
        .collect()
}

/// An agent description that could not be parsed.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error(
    "unknown agent {0:?}, expected `random`, `greedy`, `mcts:<iterations>[:<random|greedy>[:<rounds>[:<maxn|paranoid>]]]` or `puct[b]:<iterations>:<model-file>`"
)]
pub struct InvalidAgentSpec(String);

impl FromStr for AgentSpec {
    type Err = InvalidAgentSpec;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let invalid = || InvalidAgentSpec(text.to_owned());
        match text.split_once(':') {
            None if text == "random" => Ok(Self::Random),
            None if text == "greedy" => Ok(Self::Greedy),
            Some(("mcts", settings)) => parse_mcts(settings).ok_or_else(invalid),
            Some(("puct", settings)) => {
                parse_puct(settings, LogitBonusKind::None).ok_or_else(invalid)
            }
            Some(("puctb", settings)) => {
                parse_puct(settings, LogitBonusKind::Prior).ok_or_else(invalid)
            }
            Some(("puctd", settings)) => {
                parse_puct(settings, LogitBonusKind::DenyBlack).ok_or_else(invalid)
            }
            _ => Err(invalid()),
        }
    }
}

/// Parses `<iterations>[:<random|greedy>[:<rounds>[:<maxn|paranoid>]]]`.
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
    let rivalry = match parts.next() {
        None | Some("maxn") => Rivalry::MaxN,
        Some("paranoid") => Rivalry::Paranoid,
        Some(_) => return None,
    };
    if parts.next().is_some() {
        return None;
    }
    Some(AgentSpec::Mcts {
        iterations,
        playout: PlayoutSpec { policy, horizon },
        rivalry,
    })
}

/// Parses `<iterations>:<model-file>`.
fn parse_puct(settings: &str, logit_bonus: LogitBonusKind) -> Option<AgentSpec> {
    let (iterations, model) = settings.split_once(':')?;
    if model.is_empty() {
        return None;
    }
    Some(AgentSpec::Puct {
        iterations: iterations.parse().ok()?,
        model: PathBuf::from(model),
        logit_bonus,
    })
}

impl AgentSpec {
    /// Loads what the agent needs (a network) once, before any game.
    ///
    /// # Errors
    ///
    /// Fails when a model file cannot be loaded.
    pub fn prepare(self) -> Result<PreparedAgent> {
        Ok(match self {
            Self::Random => PreparedAgent::Random,
            Self::Greedy => PreparedAgent::Greedy,
            Self::Mcts {
                iterations,
                playout,
                rivalry,
            } => PreparedAgent::Mcts {
                iterations,
                playout,
                rivalry,
            },
            Self::Puct {
                iterations,
                model,
                logit_bonus,
            } => {
                let network =
                    NetworkEvaluator::load(&model, ModelConfig::default(), default_device())?;
                PreparedAgent::Puct {
                    iterations,
                    evaluator: Box::new(match logit_bonus {
                        LogitBonusKind::None => network,
                        LogitBonusKind::Prior => network.with_logit_bonus(azul_prior_bonus::bonus),
                        LogitBonusKind::DenyBlack => network.with_logit_bonus(deny_black),
                    }),
                }
            }
        })
    }
}

/// An agent ready to be built for each game.
#[derive(Debug, Clone)]
pub enum PreparedAgent {
    /// See [`AgentSpec::Random`].
    Random,
    /// See [`AgentSpec::Greedy`].
    Greedy,
    /// See [`AgentSpec::Mcts`].
    Mcts {
        /// Simulations per move.
        iterations: u32,
        /// Simulation beyond the tree.
        playout: PlayoutSpec,
        /// Goal assumed of the other players.
        rivalry: Rivalry,
    },
    /// See [`AgentSpec::Puct`], with the network loaded.
    Puct {
        /// Simulations per move.
        iterations: u32,
        /// Loaded network; cloning shares its weights.
        evaluator: Box<NetworkEvaluator>,
    },
}

impl PreparedAgent {
    /// Builds the agent, its randomness determined by `seed`.
    #[must_use]
    pub fn build(&self, seed: u64) -> Box<dyn Agent> {
        match self {
            Self::Random => Box::new(RandomAgent::new(seed)),
            Self::Greedy => Box::new(PolicyAgent::new(GreedyPolicy::new(seed, 0.0))),
            Self::Mcts {
                iterations,
                playout,
                rivalry,
            } => playout_search(*iterations, *playout, *rivalry, seed),
            Self::Puct {
                iterations,
                evaluator,
            } => mcts_agent(
                SearchConfig::puct(*iterations),
                evaluator.as_ref().clone(),
                seed,
            ),
        }
    }
}

fn playout_search(
    iterations: u32,
    playout: PlayoutSpec,
    rivalry: Rivalry,
    seed: u64,
) -> Box<dyn Agent> {
    let config = SearchConfig {
        iterations,
        rivalry,
        ..SearchConfig::default()
    };
    match playout.policy {
        PolicyKind::Uniform => {
            let policy = UniformPolicy::new(seed);
            mcts_agent(config, Playout::new(policy, playout.horizon), seed)
        }
        PolicyKind::Greedy => {
            let policy = GreedyPolicy::new(seed, GreedyPolicy::DEFAULT_EXPLORATION_RATE);
            mcts_agent(config, Playout::new(policy, playout.horizon), seed)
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
            rivalry: Rivalry::MaxN,
        }
    }

    #[test]
    fn parses_greedy() {
        assert_eq!("greedy".parse(), Ok(AgentSpec::Greedy));
    }

    #[test]
    fn parses_paranoid_search() {
        assert_eq!(
            "mcts:300:greedy:1:paranoid".parse(),
            Ok(AgentSpec::Mcts {
                iterations: 300,
                playout: PlayoutSpec {
                    policy: PolicyKind::Greedy,
                    horizon: Horizon::Rounds(1),
                },
                rivalry: Rivalry::Paranoid,
            })
        );
    }

    #[test]
    fn rejects_unknown_rivalry() {
        assert!("mcts:300:greedy:1:kind".parse::<AgentSpec>().is_err());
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
    fn parses_puct_with_model_file() {
        assert_eq!(
            "puct:400:models/gen0.bpk".parse(),
            Ok(AgentSpec::Puct {
                iterations: 400,
                model: PathBuf::from("models/gen0.bpk"),
                logit_bonus: LogitBonusKind::None,
            })
        );
    }

    #[test]
    fn parses_puct_with_logit_bonus() {
        assert_eq!(
            "puctb:400:models/gen0.bpk".parse(),
            Ok(AgentSpec::Puct {
                iterations: 400,
                model: PathBuf::from("models/gen0.bpk"),
                logit_bonus: LogitBonusKind::Prior,
            })
        );
    }

    #[test]
    fn parses_puct_denying_black() {
        assert_eq!(
            "puctd:400:models/gen0.bpk".parse(),
            Ok(AgentSpec::Puct {
                iterations: 400,
                model: PathBuf::from("models/gen0.bpk"),
                logit_bonus: LogitBonusKind::DenyBlack,
            })
        );
    }

    #[test]
    fn deny_black_favours_only_moves_taking_black() {
        let game = azul_engine::Game::with_players(2, 0).expect("two players");
        let moves = game.legal_moves();
        let bonus = deny_black(&game, &moves);

        for (chosen, value) in moves.iter().zip(bonus) {
            assert_eq!(value > 0.0, chosen.color == azul_engine::Color::Black);
        }
    }

    #[test]
    fn rejects_puct_without_model() {
        assert!("puct:400".parse::<AgentSpec>().is_err());
    }

    #[test]
    fn preparing_puct_with_missing_model_fails() {
        let spec = AgentSpec::Puct {
            iterations: 10,
            model: PathBuf::from("/nonexistent/model.bpk"),
            logit_bonus: LogitBonusKind::None,
        };

        assert!(spec.prepare().is_err());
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
