use std::path::Path;

use anyhow::{Context, Result};
use azul_encoding::{MOVE_SLOTS, Position, encode, seats, slot_of};
use azul_engine::{Game, MAX_PLAYER_COUNT, Move};
use azul_mcts::{Evaluation, Evaluator, LeafRequest, Value};
use burn::module::{Module, ModuleMapper, Param};
use burn::prelude::*;
use burn::tensor::{DType, FloatDType};

use crate::batch::position_tensors;
use crate::{AzulNet, ModelConfig};

/// Judges leaves with the network: share of the win of every player and
/// move priors.
#[derive(Debug, Clone)]
pub struct NetworkEvaluator {
    network: AzulNet,
    device: Device,
    /// Precision of the network weights, hence of its inputs.
    precision: FloatDType,
}

impl NetworkEvaluator {
    /// Evaluator running `network` on `device` (a device without autodiff).
    #[must_use]
    pub const fn new(network: AzulNet, device: Device) -> Self {
        Self {
            network,
            device,
            precision: FloatDType::F32,
        }
    }

    /// The network evaluated.
    #[must_use]
    pub const fn network(&self) -> &AzulNet {
        &self.network
    }

    /// Same network computing in half precision: faster on tensor cores,
    /// about three significant digits.
    #[must_use]
    pub fn half_precision(self) -> Self {
        let precision = FloatDType::F16;
        Self {
            network: self.network.map(&mut CastWeights(precision)),
            precision,
            ..self
        }
    }

    /// Loads weights saved by training, for a network of shape `config`.
    ///
    /// # Errors
    ///
    /// Fails when the file is missing or does not match `config`.
    pub fn load(path: &Path, config: ModelConfig, device: Device) -> Result<Self> {
        let network = AzulNet::new(config, &device)
            .load_weights(path)
            .with_context(|| format!("cannot load network from {}", path.display()))?;
        Ok(Self::new(network, device))
    }

    /// Same as [`Self::load`], from the bytes of a saved file.
    ///
    /// # Errors
    ///
    /// Fails when the bytes are not weights for a network of shape `config`.
    pub fn from_bytes(bytes: Vec<u8>, config: ModelConfig, device: Device) -> Result<Self> {
        let network = AzulNet::new(config, &device)
            .load_weight_bytes(bytes)
            .context("cannot load network from bytes")?;
        Ok(Self::new(network, device))
    }
}

impl NetworkEvaluator {
    /// Evaluates every request with one network call; finished games get
    /// their exact result.
    #[must_use]
    pub fn evaluate_batch(&self, requests: &[LeafRequest]) -> Vec<Evaluation> {
        let positions: Vec<Position> = requests
            .iter()
            .filter(|request| request.game.outcome().is_none())
            .map(|request| encode(&request.game))
            .collect();
        let mut predictions = self.predict(&positions).into_iter();
        requests
            .iter()
            .map(|request| match request.game.outcome() {
                Some(_) => Evaluation {
                    value: Value::of_finished(&request.game),
                    priors: Vec::new(),
                },
                None => {
                    let (seat_values, logits) =
                        predictions.next().expect("one prediction per open game");
                    from_prediction(request, &seat_values, &logits)
                }
            })
            .collect()
    }

    /// Share of the win of every seat and move logits, per position.
    fn predict(&self, positions: &[Position]) -> Vec<(Vec<f32>, Vec<f32>)> {
        if positions.is_empty() {
            return Vec::new();
        }
        let position_refs: Vec<&Position> = positions.iter().collect();
        let (tokens, token_types) = position_tensors(&position_refs, &self.device);
        let prediction = self
            .network
            .forward(tokens.cast(self.precision), token_types);
        let values = floats(prediction.value);
        let logits = floats(prediction.policy_logits);
        values
            .chunks(MAX_PLAYER_COUNT)
            .map(<[f32]>::to_vec)
            .zip(logits.chunks(MOVE_SLOTS).map(<[f32]>::to_vec))
            .collect()
    }
}

impl Evaluator for NetworkEvaluator {
    fn evaluate(&mut self, game: Game, moves: &[Move]) -> Evaluation {
        let request = LeafRequest {
            game,
            moves: moves.to_vec(),
        };
        self.evaluate_batch(&[request])
            .pop()
            .expect("one evaluation per request")
    }
}

/// Evaluation from the seat values of `request`'s position, put back in
/// turn order.
fn from_prediction(request: &LeafRequest, seat_values: &[f32], logits: &[f32]) -> Evaluation {
    let mut shares = [0.0; MAX_PLAYER_COUNT];
    for (player, &value) in seats(&request.game).zip(seat_values) {
        shares[player.index()] = f64::from(value);
    }
    Evaluation {
        value: Value::from_shares(shares),
        priors: softmax_over(logits, &request.moves),
    }
}

/// Reads a tensor of any float precision as `f32`.
fn floats<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor
        .into_data_dtype(DType::F32)
        .try_to_vec()
        .expect("tensor converted to f32")
}

/// Converts every float weight to one precision.
struct CastWeights(FloatDType);

impl ModuleMapper for CastWeights {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let precision = self.0;
        param.map(|weights| weights.cast(precision))
    }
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
    use azul_engine::PlayerId;

    use super::*;
    use crate::test_support::{SMALL, device};

    /// Half precision keeps about three significant digits.
    const HALF_TOLERANCE: f64 = 1e-2;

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

        let for_mover = evaluation.value.for_player(PlayerId::SECOND);
        assert!((for_mover - f64::from(raw[0])).abs() < 1e-6);
    }

    #[test]
    fn seat_values_go_back_to_their_players() {
        let mut evaluator = evaluator();
        let mut game = Game::with_players(3, 5).expect("three players");
        game.play(game.legal_moves()[0]).expect("legal move");
        let (tokens, token_types) = position_tensors(&[&encode(&game)], &evaluator.device);
        let raw: Vec<f32> = evaluator
            .network
            .forward(tokens, token_types)
            .value
            .into_data()
            .try_to_vec()
            .expect("tensor holds f32");

        let value = evaluator.evaluate(game, &[]).value;

        let players = [1, 2, 0].map(|index| PlayerId::new(index).expect("seat index"));
        for (player, &seat_value) in players.iter().zip(&raw) {
            assert!((value.for_player(*player) - f64::from(seat_value)).abs() < 1e-6);
        }
    }

    fn finished_game() -> Game {
        let mut game = Game::new(2);
        while let Some(&chosen) = game.legal_moves().first() {
            game.play(chosen).expect("legal move");
        }
        game
    }

    fn request(game: Game) -> LeafRequest {
        let moves = game.legal_moves();
        LeafRequest { game, moves }
    }

    #[test]
    fn batch_matches_one_by_one_evaluation() {
        let mut evaluator = evaluator();
        let requests = vec![
            request(Game::new(1)),
            request(finished_game()),
            request(second_player_to_move()),
        ];

        let batched = evaluator.evaluate_batch(&requests);

        assert_eq!(batched.len(), requests.len());
        for (request, batched) in requests.iter().zip(&batched) {
            let single = evaluator.evaluate(request.game.clone(), &request.moves);
            let value_gap = (single.value.for_player(PlayerId::FIRST)
                - batched.value.for_player(PlayerId::FIRST))
            .abs();
            assert!(value_gap < 1e-5, "value gap {value_gap}");
            assert_eq!(single.priors.len(), batched.priors.len());
            for (one, other) in single.priors.iter().zip(&batched.priors) {
                assert!((one - other).abs() < 1e-5, "prior {one} vs {other}");
            }
        }
    }

    #[test]
    fn half_precision_stays_close_to_single_precision() {
        let single = evaluator();
        let half = single.clone().half_precision();
        let requests = vec![request(Game::new(1)), request(second_player_to_move())];

        let pairs = single
            .evaluate_batch(&requests)
            .into_iter()
            .zip(half.evaluate_batch(&requests));

        for (one, other) in pairs {
            let value_gap = (one.value.for_player(PlayerId::FIRST)
                - other.value.for_player(PlayerId::FIRST))
            .abs();
            assert!(value_gap < HALF_TOLERANCE, "value gap {value_gap}");
            for (one, other) in one.priors.iter().zip(&other.priors) {
                assert!(
                    (one - other).abs() < HALF_TOLERANCE as f32,
                    "prior {one} vs {other}"
                );
            }
        }
    }

    #[test]
    fn finished_game_gets_its_exact_result() {
        let mut game = Game::new(2);
        while let Some(&chosen) = game.legal_moves().first() {
            game.play(chosen).expect("legal move");
        }
        let expected = Value::of_finished(&game);

        let evaluation = evaluator().evaluate(game, &[]);

        assert_eq!(evaluation.value, expected);
    }
}
