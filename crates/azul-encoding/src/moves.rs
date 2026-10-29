use azul_engine::{Color, Destination, FactoryId, Game, MAX_FACTORY_COUNT, Move, Row, Source};

/// Factories of a four-player game plus the center.
pub const SOURCE_COUNT: usize = MAX_FACTORY_COUNT + 1;
/// Five pattern lines plus the floor.
pub const DESTINATION_COUNT: usize = 6;
/// Move slots owned by one source: every color to every destination.
pub const MOVES_PER_SOURCE: usize = Color::COUNT * DESTINATION_COUNT;
/// Every move slot, legal or not.
pub const MOVE_SLOTS: usize = SOURCE_COUNT * MOVES_PER_SOURCE;

const CENTER_INDEX: usize = MAX_FACTORY_COUNT;
const FLOOR_INDEX: usize = DESTINATION_COUNT - 1;

/// Slot of `chosen`: `(source × colors + color) × destinations + destination`.
#[must_use]
pub fn slot_of(chosen: Move) -> usize {
    let source = match chosen.source {
        Source::Factory(factory_id) => factory_id.index(),
        Source::Center => CENTER_INDEX,
    };
    let destination = match chosen.destination {
        Destination::PatternLine(row) => row.index(),
        Destination::Floor => FLOOR_INDEX,
    };
    (source * Color::COUNT + chosen.color.index()) * DESTINATION_COUNT + destination
}

/// Move stored in `slot`, `None` outside `0..MOVE_SLOTS`.
#[must_use]
pub fn move_from_slot(slot: usize) -> Option<Move> {
    if slot >= MOVE_SLOTS {
        return None;
    }
    let source_index = slot / MOVES_PER_SOURCE;
    let color_index = slot / DESTINATION_COUNT % Color::COUNT;
    let destination_index = slot % DESTINATION_COUNT;
    let source = if source_index == CENTER_INDEX {
        Source::Center
    } else {
        Source::Factory(FactoryId::ALL[source_index])
    };
    let destination = if destination_index == FLOOR_INDEX {
        Destination::Floor
    } else {
        Destination::PatternLine(Row::ALL[destination_index])
    };
    Some(Move {
        source,
        color: Color::ALL[color_index],
        destination,
    })
}

/// `true` at the slot of every legal move of `game`.
#[must_use]
pub fn legal_mask(game: &Game) -> [bool; MOVE_SLOTS] {
    let mut mask = [false; MOVE_SLOTS];
    for legal in game.legal_moves() {
        mask[slot_of(legal)] = true;
    }
    mask
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_slot_round_trips() {
        for slot in 0..MOVE_SLOTS {
            let chosen = move_from_slot(slot).expect("slot is in range");

            assert_eq!(slot_of(chosen), slot);
        }
    }

    #[test]
    fn slots_beyond_range_hold_no_move() {
        assert_eq!(move_from_slot(MOVE_SLOTS), None);
    }

    #[test]
    fn slots_are_grouped_by_source() {
        let center_floor = Move {
            source: Source::Center,
            color: Color::White,
            destination: Destination::Floor,
        };

        assert_eq!(slot_of(center_floor), MOVE_SLOTS - 1);
    }

    #[test]
    fn mask_marks_exactly_the_legal_moves() {
        let game = Game::new(3);

        let mask = legal_mask(&game);

        let marked: Vec<Move> = (0..MOVE_SLOTS)
            .filter(|&slot| mask[slot])
            .filter_map(move_from_slot)
            .collect();
        let mut legal = game.legal_moves();
        legal.sort();
        let mut marked_sorted = marked;
        marked_sorted.sort();
        assert_eq!(marked_sorted, legal);
    }

    #[test]
    fn four_player_masks_reach_the_last_factory() {
        let game = Game::with_players(4, 3).expect("four players");

        let mask = legal_mask(&game);

        let last_factory = (MAX_FACTORY_COUNT - 1) * MOVES_PER_SOURCE;
        assert!(mask[last_factory..last_factory + MOVES_PER_SOURCE].contains(&true));
    }

    #[test]
    fn first_factory_first_row_is_slot_zero() {
        let chosen = Move {
            source: Source::Factory(FactoryId::ALL[0]),
            color: Color::Blue,
            destination: Destination::PatternLine(Row::ALL[0]),
        };

        assert_eq!(slot_of(chosen), 0);
    }
}
