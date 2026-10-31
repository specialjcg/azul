use azul_encoding::{
    EXTRA_SEAT_FEATURE, FEATURE_COUNT, GLOBAL_TOKEN, LEGACY_ROLES, LEGACY_TOKEN_TYPE_COUNT,
    MOVE_SLOTS, MOVES_PER_SOURCE, SOURCE_COUNT, TOKEN_COUNT, TOKEN_TYPE_COUNT, tokens_in_play,
};
use azul_engine::MAX_PLAYER_COUNT;
use burn::nn::transformer::{
    TransformerEncoder, TransformerEncoderConfig, TransformerEncoderInput,
};
use burn::nn::{Embedding, EmbeddingConfig, Linear, LinearConfig, Relu};
use std::path::Path;

use burn::module::Param;
use burn::prelude::*;
use burn::store::{ModuleRecord, RecordError};
use burn::tensor::Bytes;
use burn::tensor::activation::softmax;

/// Feed-forward width of each transformer layer, relative to the token width.
const FEED_FORWARD_RATIO: usize = 4;
/// Logit penalty that rules out a seat or a move source not in play: its
/// share of the win, or of the moves, is 0.
const ABSENT_PENALTY: f32 = 1e4;
/// Seats every game has.
const FEWEST_PLAYERS: usize = 2;
/// Seat flags of the global token, one per seat beyond the second.
const EXTRA_SEATS: usize = MAX_PLAYER_COUNT - FEWEST_PLAYERS;

/// Network size.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelConfig {
    /// Width of every token embedding.
    pub width: usize,
    /// Transformer layers.
    pub layers: usize,
    /// Attention heads per layer; must divide `width`.
    pub heads: usize,
    /// Dropout rate in the trunk, only active on an autodiff device.
    pub dropout: f64,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            width: 128,
            layers: 4,
            heads: 4,
            dropout: 0.0,
        }
    }
}

/// Network outputs for a batch.
#[derive(Debug, Clone)]
pub struct Prediction {
    /// Unnormalized move scores, `[batch, MOVE_SLOTS]`.
    pub policy_logits: Tensor<2>,
    /// Expected share of the win of every seat, the player to move first,
    /// 0 for seats out of play, `[batch, MAX_PLAYER_COUNT]`.
    pub value: Tensor<2>,
    /// 1 for every seat in play, else 0, `[batch, MAX_PLAYER_COUNT]`.
    pub seats: Tensor<2>,
    /// Final score difference for the player to move, squashed into
    /// `-1..=1` as [`azul_encoding::margin_target`] does, `[batch, 1]`.
    pub margin: Tensor<2>,
}

/// Token embedding, transformer trunk, and policy, value and margin heads;
/// the margin head shares the value head's hidden layer.
#[derive(Module, Debug)]
pub struct AzulNet {
    feature_projection: Linear,
    token_type_embedding: Embedding,
    trunk: TransformerEncoder,
    policy_head: Linear,
    value_hidden: Linear,
    value_output: Linear,
    /// Always present, except while loading weights saved without it.
    margin_output: Option<Linear>,
    activation: Relu,
}

impl AzulNet {
    /// Network with fresh weights on `device`.
    #[must_use]
    pub fn new(config: ModelConfig, device: &Device) -> Self {
        let trunk = TransformerEncoderConfig::new(
            config.width,
            FEED_FORWARD_RATIO * config.width,
            config.heads,
            config.layers,
        )
        .with_dropout(config.dropout)
        .with_norm_first(true);
        Self {
            feature_projection: LinearConfig::new(FEATURE_COUNT, config.width).init(device),
            token_type_embedding: EmbeddingConfig::new(TOKEN_TYPE_COUNT, config.width).init(device),
            trunk: trunk.init(device),
            policy_head: LinearConfig::new(config.width, MOVES_PER_SOURCE).init(device),
            value_hidden: LinearConfig::new(config.width, config.width).init(device),
            value_output: LinearConfig::new(config.width, MAX_PLAYER_COUNT).init(device),
            margin_output: Some(LinearConfig::new(config.width, 1).init(device)),
            activation: Relu::new(),
        }
    }

    /// Predicts from `tokens` `[batch, TOKEN_COUNT, FEATURE_COUNT]` and the
    /// matching token roles `[batch, TOKEN_COUNT]`.
    ///
    /// Tokens out of play (factories and seats a game of fewer players
    /// lacks) are left out of attention and pooling, and their moves out of
    /// the policy, so a two-player game sees the 21 tokens and 180 move
    /// slots of the two-player network.
    pub fn forward(&self, tokens: Tensor<3>, token_types: Tensor<2, Int>) -> Prediction {
        let [batch_size, _, _] = tokens.dims();
        let device = tokens.device();
        let extra_seats = extra_seats(tokens.clone());
        let seats = Tensor::cat(
            vec![
                Tensor::<2>::ones([batch_size, FEWEST_PLAYERS], &device).cast(extra_seats.dtype()),
                extra_seats.clone(),
            ],
            1,
        );
        let in_play = token_presence(extra_seats);
        let embedded = self.feature_projection.forward(tokens)
            + self.token_type_embedding.forward(token_types);
        let input =
            TransformerEncoderInput::new(embedded).mask_pad(in_play.clone().lower_elem(0.5));
        let encoded = self.trunk.forward(input);
        let [_, _, width] = encoded.dims();

        // Sources come first (factories, then center), in move-slot order.
        let sources = encoded.clone().slice(s![.., 0..SOURCE_COUNT, ..]);
        let absent_sources =
            penalty(in_play.clone().slice(s![.., 0..SOURCE_COUNT])).unsqueeze_dim::<3>(2);
        let policy_logits =
            (self.policy_head.forward(sources) + absent_sources).reshape([batch_size, MOVE_SLOTS]);

        let weights = in_play.unsqueeze_dim::<3>(2);
        let pooled = (encoded * weights.clone())
            .sum_dim(1)
            .div(weights.sum_dim(1))
            .reshape([batch_size, width]);
        let hidden = self.activation.forward(self.value_hidden.forward(pooled));
        let value = softmax(
            self.value_output.forward(hidden.clone()) + penalty(seats.clone()),
            1,
        );
        let margin = self
            .margin_output
            .as_ref()
            .expect("networks carry a margin head")
            .forward(hidden)
            .tanh();
        Prediction {
            policy_logits,
            value,
            seats,
            margin,
        }
    }

    /// Loads weights saved by training. Weights of a two-player network
    /// load too (see [`Self::from_two_player`]), with or without the margin
    /// head; a missing margin head keeps its fresh weights.
    ///
    /// # Errors
    ///
    /// Fails when the file is missing or matches neither shape.
    pub fn load_weights(self, path: &Path) -> Result<Self, RecordError> {
        self.load_record(ModuleRecord::load(path)?)
    }

    /// Same as [`Self::load_weights`], from the bytes of a saved file.
    ///
    /// # Errors
    ///
    /// Fails when the bytes are not a weights file of either shape.
    pub fn load_weight_bytes(self, bytes: Vec<u8>) -> Result<Self, RecordError> {
        self.load_record(ModuleRecord::from_bytes(Bytes::from_bytes_vec(bytes))?)
    }

    fn load_record(self, record: ModuleRecord) -> Result<Self, RecordError> {
        let fresh_margin = self.margin_output.clone();
        let two_player = self.clone().two_player_shape();
        self.try_load_record(record.clone()).or_else(|error| {
            two_player
                .clone()
                .try_load_record(record.clone())
                .or_else(|_| {
                    Self {
                        margin_output: None,
                        ..two_player
                    }
                    .try_load_record(record)
                    .map(|network| Self {
                        margin_output: fresh_margin,
                        ..network
                    })
                })
                .map(Self::from_two_player)
                .map_err(|_| error)
        })
    }

    /// Same network with the shapes of a two-player network: 17 token roles
    /// and a single value output, the mover's win probability.
    fn two_player_shape(self) -> Self {
        let [width, _] = self.value_output.weight.dims();
        let device = self.value_output.weight.device();
        Self {
            token_type_embedding: EmbeddingConfig::new(LEGACY_TOKEN_TYPE_COUNT, width)
                .init(&device),
            value_output: LinearConfig::new(width, 1).init(&device),
            ..self
        }
    }

    /// Network for two to four players from a two-player one: every other
    /// seat starts from the opponent's role embeddings, and the mover's
    /// value logit faces zero logits, so that with two players the softmax
    /// gives back the sigmoid of the two-player network.
    fn from_two_player(two_player: Self) -> Self {
        let embedding = two_player.token_type_embedding.weight.val();
        let device = embedding.device();
        let roles = Tensor::<1, Int>::from_data(
            TensorData::new(LEGACY_ROLES.map(i64::from).to_vec(), [TOKEN_TYPE_COUNT]),
            &device,
        );
        let mut token_type_embedding = two_player.token_type_embedding;
        token_type_embedding.weight = trainable(embedding.select(0, roles));

        let mut value_output = two_player.value_output;
        let other_seats = MAX_PLAYER_COUNT - 1;
        let weight = value_output.weight.val();
        let [width, _] = weight.dims();
        value_output.weight = trainable(Tensor::cat(
            vec![weight, Tensor::zeros([width, other_seats], &device)],
            1,
        ));
        value_output.bias = value_output.bias.map(|bias| {
            trainable(Tensor::cat(
                vec![bias.val(), Tensor::zeros([other_seats], &device)],
                0,
            ))
        });
        Self {
            token_type_embedding,
            value_output,
            ..two_player
        }
    }
}

/// Parameter holding the values of `tensor`, computed from other ones: its
/// values copied, so that autodiff tracks it as a leaf it can train.
fn trainable<const D: usize>(tensor: Tensor<D>) -> Param<Tensor<D>> {
    let device = tensor.device();
    Param::from_tensor(Tensor::from_data(tensor.into_data(), &device))
}

/// Seat flags of the global token, `[batch, EXTRA_SEATS]`: 1 for every
/// seat beyond the second in play.
fn extra_seats(tokens: Tensor<3>) -> Tensor<2> {
    let [batch_size, _, _] = tokens.dims();
    tokens
        .slice(s![
            ..,
            GLOBAL_TOKEN..=GLOBAL_TOKEN,
            EXTRA_SEAT_FEATURE..EXTRA_SEAT_FEATURE + EXTRA_SEATS
        ])
        .reshape([batch_size, EXTRA_SEATS])
}

/// 1 for every token in play, else 0, `[batch, TOKEN_COUNT]`: the tokens of
/// a two-player game, plus those every extra seat brings.
fn token_presence(extra_seats: Tensor<2>) -> Tensor<2> {
    let [batch_size, _] = extra_seats.dims();
    let device = extra_seats.device();
    let dtype = extra_seats.dtype();
    let presence = |players| tokens_in_play(players).map(|in_play| f32::from(u8::from(in_play)));
    let mut rows = presence(FEWEST_PLAYERS).to_vec();
    for players in FEWEST_PLAYERS + 1..=MAX_PLAYER_COUNT {
        let (with, without) = (presence(players), presence(players - 1));
        rows.extend(
            with.iter()
                .zip(without)
                .map(|(with, without)| with - without),
        );
    }
    let basis = Tensor::<2>::from_data(
        TensorData::new(rows, [EXTRA_SEATS + 1, TOKEN_COUNT]),
        &device,
    )
    .cast(dtype);
    let one = Tensor::<2>::ones([batch_size, 1], &device).cast(dtype);
    Tensor::cat(vec![one, extra_seats], 1).matmul(basis)
}

/// Logit penalty of what `in_play` flags as absent, 0 for the rest.
fn penalty(in_play: Tensor<2>) -> Tensor<2> {
    in_play.sub_scalar(1.0).mul_scalar(ABSENT_PENALTY)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Batch;
    use crate::test_support::{SMALL, device, opening_sample};
    use azul_encoding::slot_from_two_player;

    const FIRST_FACTORY: usize = 0;
    const SECOND_FACTORY: usize = 1;

    fn predict(samples: &[azul_encoding::Sample]) -> Prediction {
        let device = device();
        let batch = Batch::new(samples, &device);
        AzulNet::new(SMALL, &device).forward(batch.tokens, batch.token_types)
    }

    fn floats(tensor: Tensor<2>) -> Vec<f32> {
        tensor.into_data().try_to_vec().expect("tensor holds f32")
    }

    #[test]
    fn predicts_one_logit_per_move_slot_and_one_value() {
        let prediction = predict(&[opening_sample(1), opening_sample(2)]);

        assert_eq!(prediction.policy_logits.dims(), [2, MOVE_SLOTS]);
        assert_eq!(prediction.value.dims(), [2, MAX_PLAYER_COUNT]);
    }

    #[test]
    fn value_shares_one_win_among_the_seats_in_play() {
        for players in 2..=4 {
            let values = floats(predict(&[sample_of(players)]).value);

            let (in_play, out_of_play) = values.split_at(usize::from(players));
            assert!((in_play.iter().sum::<f32>() - 1.0).abs() < 1e-5);
            assert!(in_play.iter().all(|&share| share > 0.0));
            assert!(out_of_play.iter().all(|&share| share == 0.0));
        }
    }

    #[test]
    fn two_player_weights_load_as_a_two_to_four_player_network() {
        let device = device();
        let two_player = AzulNet::new(SMALL, &device).two_player_shape();
        let path = weights_file("two-player");
        two_player
            .clone()
            .save_file(&path)
            .expect("saving succeeds");

        let loaded = AzulNet::new(SMALL, &device).load_weights(&path);
        std::fs::remove_file(&path).ok();

        let loaded = loaded.expect("two-player weights load");
        let embedding = |network: &AzulNet, role: usize| {
            floats(
                network
                    .token_type_embedding
                    .weight
                    .val()
                    .slice(s![role..=role, ..]),
            )
        };
        let opponent_score = 15;
        let last_seat_score = TOKEN_TYPE_COUNT - 2;
        assert_eq!(
            embedding(&loaded, last_seat_score),
            embedding(&two_player, opponent_score)
        );
        let value_weights = floats(loaded.value_output.weight.val());
        let mover_weights = floats(two_player.value_output.weight.val());
        for (row, mover_weight) in value_weights.chunks(MAX_PLAYER_COUNT).zip(mover_weights) {
            assert_eq!(row, [mover_weight, 0.0, 0.0, 0.0]);
        }
    }

    #[test]
    fn two_player_weights_can_be_trained() {
        let device = device().autodiff();
        let path = weights_file("trainable");
        AzulNet::new(SMALL, &device)
            .two_player_shape()
            .save_file(&path)
            .expect("saving succeeds");

        let network = AzulNet::new(SMALL, &device).load_weights(&path);
        let network = network.expect("two-player weights load");
        let mut trainer = crate::Trainer::new(network, crate::TrainConfig::default());

        let losses = trainer.step(Batch::new(&[opening_sample(1)], &device));
        std::fs::remove_file(&path).ok();

        assert!(losses.total().is_finite());
    }

    /// Policy logits and mover's win probability of the two-player network
    /// these weights were shaped for, on the two-player encoding of
    /// `position`: 5 factories, center, two boards and the round, under
    /// their 17 roles.
    fn two_player_forward(
        network: &AzulNet,
        position: &azul_encoding::Position,
        device: &Device,
    ) -> (Vec<f32>, f32) {
        const FACTORIES: usize = 5;
        let center = SOURCE_COUNT - 1;
        let boards = SOURCE_COUNT..SOURCE_COUNT + 14;
        let mut rows = position.tokens[..FACTORIES].to_vec();
        rows.push(position.tokens[center]);
        rows.extend_from_slice(&position.tokens[boards]);
        let mut global = [0.0; FEATURE_COUNT];
        global[0] = position.tokens[GLOBAL_TOKEN][0];
        rows.push(global);
        let roles: Vec<i64> = [0; FACTORIES].into_iter().chain(1..=16).collect();
        let count = rows.len();
        let tokens = Tensor::<3>::from_data(
            TensorData::new(rows.concat(), [1, count, FEATURE_COUNT]),
            device,
        );
        let roles = Tensor::<2, Int>::from_data(TensorData::new(roles, [1, count]), device);

        let embedded = network.feature_projection.forward(tokens)
            + network.token_type_embedding.forward(roles);
        let encoded = network
            .trunk
            .forward(TransformerEncoderInput::new(embedded));
        let policy = network
            .policy_head
            .forward(encoded.clone().slice(s![.., 0..=FACTORIES, ..]))
            .reshape([1, (FACTORIES + 1) * MOVES_PER_SOURCE]);
        let pooled = encoded.mean_dim(1).reshape([1, SMALL.width]);
        let hidden = network
            .activation
            .forward(network.value_hidden.forward(pooled));
        let value = burn::tensor::activation::sigmoid(network.value_output.forward(hidden));
        (floats(policy), floats(value)[0])
    }

    #[test]
    fn two_player_weights_play_two_players_as_before() {
        let device = device();
        let two_player = AzulNet::new(SMALL, &device).two_player_shape();
        let converted = AzulNet::from_two_player(two_player.clone());
        let sample = sample_of(2);
        let (expected_policy, expected_value) =
            two_player_forward(&two_player, &sample.position, &device);

        let batch = Batch::new(&[sample], &device);
        let prediction = converted.forward(batch.tokens, batch.token_types);

        let value = floats(prediction.value)[0];
        assert!(
            (value - expected_value).abs() < 1e-5,
            "{value} vs {expected_value}"
        );
        let policy = floats(prediction.policy_logits);
        for (slot, expected) in expected_policy.iter().enumerate() {
            let current = slot_from_two_player(slot).expect("two-player slot");
            assert!(
                (policy[current] - expected).abs() < 1e-4,
                "slot {slot}: {} vs {expected}",
                policy[current]
            );
        }
    }

    #[test]
    fn absent_sources_get_no_move_probability() {
        let logits = floats(predict(&[sample_of(2)]).policy_logits);
        let probabilities = floats(burn::tensor::activation::softmax(
            Tensor::<2>::from_data(TensorData::new(logits, [1, MOVE_SLOTS]), &device()),
            1,
        ));

        let first_absent = 5 * MOVES_PER_SOURCE;
        let center = (SOURCE_COUNT - 1) * MOVES_PER_SOURCE;
        assert!(
            probabilities[first_absent..center]
                .iter()
                .all(|&p| p == 0.0)
        );
    }

    #[test]
    fn margin_is_bounded() {
        let margins = floats(predict(&[opening_sample(3), opening_sample(4)]).margin);

        assert_eq!(margins.len(), 2);
        assert!(margins.iter().all(|margin| (-1.0..=1.0).contains(margin)));
    }

    fn sample_of(players: u8) -> azul_encoding::Sample {
        let game = azul_engine::Game::with_players(players, 3).expect("two to four players");
        azul_encoding::Sample {
            position: azul_encoding::encode(&game),
            ..opening_sample(3)
        }
    }

    fn weights_file(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("azul-nn-{}-{name}.bpk", std::process::id()))
    }

    fn values(network: &AzulNet, device: &Device) -> Vec<f32> {
        let batch = Batch::new(&[opening_sample(6)], device);
        floats(network.forward(batch.tokens, batch.token_types).value)
    }

    #[test]
    fn saved_weights_load_back() {
        let device = device();
        let saved = AzulNet::new(SMALL, &device);
        let path = weights_file("full");
        saved.clone().save_file(&path).expect("saving succeeds");

        let loaded = AzulNet::new(SMALL, &device).load_weights(&path);
        let loaded_values = loaded.map(|network| values(&network, &device));
        std::fs::remove_file(&path).ok();

        assert_eq!(
            loaded_values.expect("weights match"),
            values(&saved, &device)
        );
    }

    #[test]
    fn saved_weights_load_back_from_bytes() {
        let device = device();
        let saved = AzulNet::new(SMALL, &device);
        let path = weights_file("bytes");
        saved.clone().save_file(&path).expect("saving succeeds");
        let bytes = std::fs::read(&path).expect("file was saved");
        std::fs::remove_file(&path).ok();

        let loaded = AzulNet::new(SMALL, &device).load_weight_bytes(bytes);

        assert_eq!(
            values(&loaded.expect("weights match"), &device),
            values(&saved, &device)
        );
    }

    #[test]
    fn two_player_weights_without_margin_head_load_with_a_fresh_one() {
        let device = device();
        let path = weights_file("old");
        AzulNet {
            margin_output: None,
            ..AzulNet::new(SMALL, &device).two_player_shape()
        }
        .save_file(&path)
        .expect("saving succeeds");

        let loaded = AzulNet::new(SMALL, &device)
            .load_weights(&path)
            .map(|network| network.margin_output.is_some());
        std::fs::remove_file(&path).ok();

        assert!(loaded.expect("old weights load"));
    }

    #[test]
    fn weights_of_another_shape_do_not_load() {
        let device = device();
        let path = weights_file("other");
        AzulNet::new(
            ModelConfig {
                width: 2 * SMALL.width,
                ..SMALL
            },
            &device,
        )
        .save_file(&path)
        .expect("saving succeeds");

        let loaded = AzulNet::new(SMALL, &device).load_weights(&path);
        std::fs::remove_file(&path).ok();

        assert!(loaded.is_err());
    }

    #[test]
    fn swapping_two_factories_swaps_their_move_scores() {
        let device = device();
        let network = AzulNet::new(SMALL, &device);
        let original = opening_sample(4);
        let mut swapped = original.clone();
        swapped.position.tokens.swap(FIRST_FACTORY, SECOND_FACTORY);
        let batch = Batch::new(&[original, swapped], &device);

        let logits = floats(
            network
                .forward(batch.tokens, batch.token_types)
                .policy_logits,
        );

        let (original_logits, swapped_logits) = logits.split_at(MOVE_SLOTS);
        let block = |logits: &[f32], factory: usize| {
            logits[factory * MOVES_PER_SOURCE..(factory + 1) * MOVES_PER_SOURCE].to_vec()
        };
        for (left, right) in block(original_logits, FIRST_FACTORY)
            .iter()
            .zip(block(swapped_logits, SECOND_FACTORY))
        {
            assert!((left - right).abs() < 1e-4, "{left} vs {right}");
        }
    }

    const DROPPING: ModelConfig = ModelConfig {
        dropout: 0.5,
        ..SMALL
    };

    fn values_twice(device: &Device) -> (Vec<f32>, Vec<f32>) {
        let network = AzulNet::new(DROPPING, device);
        let batch = Batch::new(&[opening_sample(5)], device);
        let once = network.forward(batch.tokens.clone(), batch.token_types.clone());
        let twice = network.forward(batch.tokens, batch.token_types);
        (floats(once.policy_logits), floats(twice.policy_logits))
    }

    #[test]
    fn dropout_leaves_inference_deterministic() {
        let (once, twice) = values_twice(&device());

        assert_eq!(once, twice);
    }

    #[test]
    fn dropout_perturbs_training_passes() {
        let (once, twice) = values_twice(&device().autodiff());

        assert_ne!(once, twice);
    }
}
