//! Fixed-size encoding of Azul positions and moves for a neural network.
//!
//! Positions are seen from the player to move, the other players following
//! in turn order, so the network learns one point of view for two to four
//! players. Moves map to `0..MOVE_SLOTS`, grouped
//! by source so a model can emit each source's 30 logits from that source's token.

mod legacy;
mod margin;
mod moves;
mod position;
mod shard;

pub use legacy::{LEGACY_ROLES, LEGACY_TOKEN_TYPE_COUNT, slot_from_two_player};
pub use margin::{MARGIN_SCALE, final_margin, margin_target};
pub use moves::{
    DESTINATION_COUNT, MOVE_SLOTS, MOVES_PER_SOURCE, SOURCE_COUNT, legal_mask, move_from_slot,
    slot_of,
};
pub use position::{
    EXTRA_SEAT_FEATURE, FEATURE_COUNT, GLOBAL_TOKEN, Position, TOKEN_COUNT, TOKEN_TYPE_COUNT,
    TOKEN_TYPES, encode, seats, tokens_in_play,
};
pub use shard::{Sample, ShardError, read_samples, write_samples};
