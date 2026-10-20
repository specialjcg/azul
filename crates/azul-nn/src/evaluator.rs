use std::path::Path;

use anyhow::{Context, Result};
use azul_encoding::{encode, slot_of};
use azul_engine::{Game, Move, PlayerId};
use azul_mcts::{Evaluation, Evaluator, Value};
use burn::module::Module;
use burn::prelude::*;

use crate::batch::position_tensors;
use crate::{AzulNet, ModelConfig};

/// Judges leaves with the network: win probability and move priors.
#[derive(Debug, Clone)]
pub struct NetworkEvaluator {
    network: AzulNet,
    device: Device,
}

impl NetworkEvaluator {
    /// Evaluator running `network` on `device` (a device without autodiff).
    #[must_use]
    pub const fn new(network: AzulNet, device: Device) -> Self {
        Self { network, device }
    }

    /// Loads weights saved by training, for a network of shape `config`.
    ///
    /// # Errors
    ///
    /// Fails when the file is missing or does not match `config`.
    pub fn load(path: &Path, config: ModelConfig, device: Device) -> Result<Self> {
        let network = AzulNet::new(config, &device)
            .try_load_file(path)
            .with_context(|| format!("cannot load network from {}", path.display()))?;
        Ok(Self::new(network, device))
    }
}

impl Evaluator for NetworkEvaluator {
    fn evaluate(&mut self, game: Game, moves: &[Move]) -> Evaluation {
        if let Some(outcome) = game.outcome() {
            return Evaluation {
                value: Value::from_outcome(outcome),
                priors: Vec::new(),
            };
        }
        let (tokens, token_types) = position_tensors(&[&encode(&game)], &self.device);
        let prediction = self.network.forward(tokens, token_types);
        let mover_value = f64::from(first_float(prediction.value));
        let first_player_value = match game.current_player() {
            PlayerId::First => mover_value,
            PlayerId::Second => 1.0 - mover_value,
        };
        let logits: Vec<f32> = prediction
            .policy_logits
            .into_data()
            .try_to_vec()
            .expect("logits are f32");
        Evaluation {
            value: Value::for_first_player(first_player_value),
            priors: softmax_over(&logits, moves),
        }
    }
}

fn first_float(tensor: Tensor<2>) -> f32 {
    let values: Vec<f32> = tensor.into_data().try_to_vec().expect("value is f32");
    values[0]
}

/// Probabilities of `moves` alone, from the logits of every move slot.
fn softmax_over(logits: &[f32], moves: &[Move]) -> Vec<f32> {
    let move_logits: Vec<f32> = moves
        .iter()
        .map(|&candidate| logits[slot_of(candidate)])
        .collect();
    let highest = move_logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f32> = move_logits
        .iter()
        .map(|logit| (logit - highest).exp())
        .collect();
    let total: f32 = weights.iter().sum();
    weights.iter().map(|weight| weight / total).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{SMALL, device};

    fn evaluator() -> NetworkEvaluator {
        let device = device();
        NetworkEvaluator::new(AzulNet::new(SMALL, &device), device)
    }

    /// Position where the second player is to move.
    fn second_player_to_move() -> Game {
        let mut game = Game::new(5);
        game.play(game.legal_moves()[0]).expect("legal move");
        game
    }

    #[test]
    fn gives_one_prior_per_move_summing_to_one() {
        let game = Game::new(1);
        let moves = game.legal_moves();

        let evaluation = evaluator().evaluate(game, &moves);

        assert_eq!(evaluation.priors.len(), moves.len());
        let total: f32 = evaluation.priors.iter().sum();
        assert!((total - 1.0).abs() < 1e-4, "priors sum to {total}");
    }

    #[test]
    fn value_is_the_network_estimate_for_the_player_to_move() {
        let mut evaluator = evaluator();
        let game = second_player_to_move();
        let (tokens, token_types) = position_tensors(&[&encode(&game)], &evaluator.device);
        let raw: Vec<f32> = evaluator
            .network
            .forward(tokens, token_types)
            .value
            .into_data()
            .try_to_vec()
            .expect("tensor holds f32");

        let evaluation = evaluator.evaluate(game, &[]);

        let for_mover = evaluation.value.for_player(PlayerId::Second);
        assert!((for_mover - f64::from(raw[0])).abs() < 1e-6);
    }

    #[test]
    fn finished_game_gets_its_exact_result() {
        let mut game = Game::new(2);
        while let Some(&chosen) = game.legal_moves().first() {
            game.play(chosen).expect("legal move");
        }
        let outcome = game.outcome().expect("game is over");

        let evaluation = evaluator().evaluate(game, &[]);

        assert_eq!(evaluation.value, Value::from_outcome(outcome));
    }
}
