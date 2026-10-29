//! Fixtures shared by the unit tests.

use azul_encoding::{MOVE_SLOTS, Sample, encode, legal_mask};
use azul_engine::Game;
use burn::prelude::Device;

use crate::ModelConfig;

pub(crate) fn device() -> Device {
    Device::flex()
}

pub(crate) const SMALL: ModelConfig = ModelConfig {
    width: 32,
    layers: 2,
    heads: 4,
    dropout: 0.0,
};

/// Two-player opening of `seed`, uniform policy over legal moves, even value.
pub(crate) fn opening_sample(seed: u64) -> Sample {
    let game = Game::new(seed);
    let mask = legal_mask(&game);
    let legal_count = mask.iter().filter(|&&is_legal| is_legal).count() as f32;
    let mut policy = [0.0; MOVE_SLOTS];
    for (share, is_legal) in policy.iter_mut().zip(mask) {
        if is_legal {
            *share = 1.0 / legal_count;
        }
    }
    Sample {
        position: encode(&game),
        policy,
        value: [0.5, 0.5, 0.0, 0.0],
        margin: Some(0.0),
    }
}
