//! Shards of formats 1 and 2, written for two players only: 21 tokens (5
//! factories, center, me, opponent, global) and 180 move slots. Their
//! samples are converted to the current encoding as they are read.

use azul_engine::MAX_PLAYER_COUNT;

use crate::position::{
    BOARD_TOKENS, CENTER_TOKEN, FIRST_BOARD_TOKEN, GLOBAL_TOKEN, PLAYER_COUNT_FEATURE,
};
use crate::{FEATURE_COUNT, MOVE_SLOTS, MOVES_PER_SOURCE, Position, TOKEN_COUNT, TOKEN_TYPE_COUNT};

/// Token roles of the two-player encoding.
pub const LEGACY_TOKEN_TYPE_COUNT: usize = 17;
/// For every token role, the two-player role a network trained on two
/// players learned for it: the opponent's roles stand for every other seat.
pub const LEGACY_ROLES: [u8; TOKEN_TYPE_COUNT] = legacy_roles();
const LEGACY_FIRST_BOARD_ROLE: usize = 2;

/// Tokens of a legacy position.
pub(crate) const LEGACY_TOKEN_COUNT: usize = 21;
/// Move slots of a legacy policy.
pub(crate) const LEGACY_MOVE_SLOTS: usize = LEGACY_SOURCE_COUNT * MOVES_PER_SOURCE;
const LEGACY_FACTORY_COUNT: usize = 5;
const LEGACY_SOURCE_COUNT: usize = LEGACY_FACTORY_COUNT + 1;
const LEGACY_CENTER_TOKEN: usize = LEGACY_FACTORY_COUNT;
const LEGACY_FIRST_BOARD_TOKEN: usize = LEGACY_CENTER_TOKEN + 1;
const LEGACY_GLOBAL_TOKEN: usize = LEGACY_TOKEN_COUNT - 1;
const NEW_CENTER_SOURCE: usize = CENTER_TOKEN;

const fn legacy_roles() -> [u8; TOKEN_TYPE_COUNT] {
    let mut roles = [0; TOKEN_TYPE_COUNT];
    let mut role = 0;
    while role < TOKEN_TYPE_COUNT - 1 {
        roles[role] = if role < LEGACY_FIRST_BOARD_ROLE {
            role as u8
        } else {
            let board_role = role - LEGACY_FIRST_BOARD_ROLE;
            let seat = board_role / BOARD_TOKENS;
            let opponent_seat = if seat > 1 { 1 } else { seat };
            (LEGACY_FIRST_BOARD_ROLE + opponent_seat * BOARD_TOKENS + board_role % BOARD_TOKENS)
                as u8
        };
        role += 1;
    }
    roles[TOKEN_TYPE_COUNT - 1] = (LEGACY_TOKEN_TYPE_COUNT - 1) as u8;
    roles
}

/// Current position of a legacy token block, row by row.
pub(crate) fn position(legacy: &[[f32; FEATURE_COUNT]]) -> Position {
    debug_assert_eq!(legacy.len(), LEGACY_TOKEN_COUNT);
    let mut tokens = [[0.0; FEATURE_COUNT]; TOKEN_COUNT];
    tokens[..LEGACY_FACTORY_COUNT].copy_from_slice(&legacy[..LEGACY_FACTORY_COUNT]);
    tokens[CENTER_TOKEN] = legacy[LEGACY_CENTER_TOKEN];
    let boards = 2 * BOARD_TOKENS;
    tokens[FIRST_BOARD_TOKEN..FIRST_BOARD_TOKEN + boards]
        .copy_from_slice(&legacy[LEGACY_FIRST_BOARD_TOKEN..LEGACY_FIRST_BOARD_TOKEN + boards]);
    tokens[GLOBAL_TOKEN][0] = legacy[LEGACY_GLOBAL_TOKEN][0];
    tokens[GLOBAL_TOKEN][PLAYER_COUNT_FEATURE] = 1.0;
    Position { tokens }
}

/// Current slot of a two-player move slot, as records and legacy shards
/// number moves: the center moves from source 5 to 9. `None` outside
/// `0..180`.
#[must_use]
pub fn slot_from_two_player(slot: usize) -> Option<usize> {
    if slot >= LEGACY_MOVE_SLOTS {
        return None;
    }
    let source = match slot / MOVES_PER_SOURCE {
        LEGACY_CENTER_TOKEN => NEW_CENTER_SOURCE,
        factory => factory,
    };
    Some(source * MOVES_PER_SOURCE + slot % MOVES_PER_SOURCE)
}

/// Current policy of a legacy policy.
pub(crate) fn policy(legacy: &[f32]) -> [f32; MOVE_SLOTS] {
    debug_assert_eq!(legacy.len(), LEGACY_MOVE_SLOTS);
    let mut policy = [0.0; MOVE_SLOTS];
    for (slot, &share) in legacy.iter().enumerate() {
        let current = slot_from_two_player(slot).expect("legacy policies hold legacy slots");
        policy[current] = share;
    }
    policy
}

/// Seat values of a two-player game where the mover expects `mover`.
pub(crate) fn value(mover: f32) -> [f32; MAX_PLAYER_COUNT] {
    let mut value = [0.0; MAX_PLAYER_COUNT];
    value[0] = mover;
    value[1] = 1.0 - mover;
    value
}

#[cfg(test)]
mod tests {
    use azul_engine::{Destination, Game, Move, Source};

    use super::*;
    use crate::{encode, slot_of};

    /// The legacy encoding of a two-player position, built back from the
    /// current one.
    fn to_legacy(position: &Position) -> Vec<[f32; FEATURE_COUNT]> {
        let tokens = &position.tokens;
        let mut legacy = Vec::with_capacity(LEGACY_TOKEN_COUNT);
        legacy.extend_from_slice(&tokens[..LEGACY_FACTORY_COUNT]);
        legacy.push(tokens[CENTER_TOKEN]);
        legacy.extend_from_slice(&tokens[FIRST_BOARD_TOKEN..FIRST_BOARD_TOKEN + 2 * BOARD_TOKENS]);
        let mut global = [0.0; FEATURE_COUNT];
        global[0] = tokens[GLOBAL_TOKEN][0];
        legacy.push(global);
        legacy
    }

    #[test]
    fn legacy_positions_convert_to_the_current_encoding() {
        let mut game = Game::new(7);
        let first = game.legal_moves()[0];
        game.play(first).expect("legal move");
        let current = encode(&game);

        assert_eq!(position(&to_legacy(&current)), current);
    }

    #[test]
    fn legacy_center_slots_move_to_the_new_center() {
        let center_floor = Move {
            source: Source::Center,
            color: azul_engine::Color::White,
            destination: Destination::Floor,
        };
        let mut legacy = [0.0; LEGACY_MOVE_SLOTS];
        legacy[LEGACY_MOVE_SLOTS - 1] = 1.0;
        legacy[0] = 0.5;

        let converted = policy(&legacy);

        assert_eq!(converted[slot_of(center_floor)], 1.0);
        assert_eq!(converted[0], 0.5);
        assert!((converted.iter().sum::<f32>() - 1.5).abs() < f32::EPSILON);
    }

    #[test]
    fn every_seat_but_mine_learns_from_the_opponent() {
        let opponent_score = LEGACY_FIRST_BOARD_ROLE + 2 * BOARD_TOKENS - 1;
        let last_seat_score = TOKEN_TYPE_COUNT - 2;

        assert_eq!(LEGACY_ROLES[..9], [0, 1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(usize::from(LEGACY_ROLES[last_seat_score]), opponent_score);
        assert_eq!(
            usize::from(LEGACY_ROLES[TOKEN_TYPE_COUNT - 1]),
            LEGACY_TOKEN_TYPE_COUNT - 1
        );
    }

    #[test]
    fn slots_beyond_two_player_range_have_no_current_slot() {
        assert_eq!(slot_from_two_player(LEGACY_MOVE_SLOTS), None);
        assert_eq!(slot_from_two_player(42), Some(42));
    }

    #[test]
    fn legacy_values_split_between_two_seats() {
        assert_eq!(value(0.75), [0.75, 0.25, 0.0, 0.0]);
    }
}
