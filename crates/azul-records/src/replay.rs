//! Replays a record through our engine, checking every move and the result.

use azul_encoding::{
    MOVE_SLOTS, Sample, encode, final_margin, move_from_slot, seats, slot_from_two_player, slot_of,
};
use azul_engine::{
    Color, Deal, DealError, Game, IllegalMove, MAX_PLAYER_COUNT, Move, Outcome, PlayerId,
    TileCounts,
};
use thiserror::Error;

use crate::record::COLOR_COUNT;
use crate::{FaienceGame, RecordedDeal};

/// A position of the replayed game and the move played from it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplayedMove {
    /// Position before the move.
    pub position: Game,
    /// The recorded move.
    pub played: Move,
}

/// A record replayed to its end.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Replay {
    /// Every move with the position it was played from.
    pub moves: Vec<ReplayedMove>,
    /// The finished game.
    pub end: Game,
}

/// Why a record cannot be replayed.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ReplayError {
    /// The game was abandoned.
    #[error("game was abandoned")]
    Unfinished,
    /// No deal recorded for a round that started.
    #[error("no deal recorded for round {0}")]
    MissingDeal(u8),
    /// A deal our engine refuses.
    #[error("round {round}: {source}")]
    BadDeal {
        /// Round, from 1.
        round: u8,
        /// Why the engine refused it.
        source: DealError,
    },
    /// An action outside the move slots.
    #[error("ply {ply}: action {action} is no move")]
    UnknownAction {
        /// Move number.
        ply: u32,
        /// Recorded action.
        action: usize,
    },
    /// The record and the engine disagree on whose turn it is.
    #[error("ply {ply}: seat {seat} moved out of turn")]
    OutOfTurn {
        /// Move number.
        ply: u32,
        /// Recorded mover.
        seat: u8,
    },
    /// A move our engine refuses.
    #[error("ply {ply}: {source}")]
    Illegal {
        /// Move number.
        ply: u32,
        /// Why the engine refused it.
        source: IllegalMove,
    },
    /// Moves ran out before the end of the game.
    #[error("game not over after the last move")]
    NotOver,
    /// Our scoring disagrees with the record.
    #[error("final scores {replayed:?}, record says {recorded:?}")]
    ScoreMismatch {
        /// Scores by our engine.
        replayed: [u16; 2],
        /// Scores in the record.
        recorded: [u16; 2],
    },
}

/// Replays `record` with its own deals.
///
/// # Errors
///
/// When the game was abandoned, or when a deal, a move or the final scores
/// disagree with our engine.
pub fn replay(record: &FaienceGame) -> Result<Replay, ReplayError> {
    if !record.result.finished {
        return Err(ReplayError::Unfinished);
    }
    let mut game = Game::new(record.seed);
    let mut dealt_round = 0;
    let mut moves = Vec::with_capacity(record.moves.len());
    for recorded in &record.moves {
        if game.round() != dealt_round {
            dealt_round = game.round();
            apply_deal(&mut game, record, dealt_round)?;
        }
        let ply = recorded.ply;
        // Records number moves on the two-player grid.
        let played = slot_from_two_player(recorded.action)
            .and_then(move_from_slot)
            .ok_or(ReplayError::UnknownAction {
                ply,
                action: recorded.action,
            })?;
        if seat_of(game.current_player()) != recorded.player {
            return Err(ReplayError::OutOfTurn {
                ply,
                seat: recorded.player,
            });
        }
        let position = game.clone();
        game.play(played)
            .map_err(|source| ReplayError::Illegal { ply, source })?;
        moves.push(ReplayedMove { position, played });
    }
    check_end(&game, record)?;
    Ok(Replay { moves, end: game })
}

/// Deals `round` (from 1) as recorded.
fn apply_deal(game: &mut Game, record: &FaienceGame, round: u8) -> Result<(), ReplayError> {
    let recorded = record
        .deals
        .get(usize::from(round) - 1)
        .ok_or(ReplayError::MissingDeal(round))?;
    game.redeal(deal_of(recorded))
        .map_err(|source| ReplayError::BadDeal { round, source })
}

fn deal_of(recorded: &RecordedDeal) -> Deal {
    Deal {
        factories: recorded.factories.map(|counts| tiles_of(&counts)),
        bag: tiles_of(&recorded.bag),
        lid: tiles_of(&recorded.lid),
    }
}

/// Counts indexed in [`Color::ALL`] order.
fn tiles_of(counts: &[u8; COLOR_COUNT]) -> TileCounts {
    let mut tiles = TileCounts::default();
    for (color, &count) in Color::ALL.into_iter().zip(counts) {
        tiles.add(color, count);
    }
    tiles
}

fn check_end(game: &Game, record: &FaienceGame) -> Result<(), ReplayError> {
    if game.outcome().is_none() {
        return Err(ReplayError::NotOver);
    }
    let replayed = PLAYERS.map(|player| game.board(player).score().value());
    if replayed != record.result.scores {
        return Err(ReplayError::ScoreMismatch {
            replayed,
            recorded: record.result.scores,
        });
    }
    Ok(())
}

const PLAYERS: [PlayerId; 2] = [PlayerId::FIRST, PlayerId::SECOND];

fn seat_of(player: PlayerId) -> u8 {
    u8::from(player)
}

impl Replay {
    /// One sample per move, the result as value. The played move is the
    /// policy target when `teaches_policy(mover)`; otherwise the policy is
    /// all zero and the sample teaches the value only.
    ///
    /// # Panics
    ///
    /// If the replayed game is not over, which [`replay`] rules out.
    #[must_use]
    pub fn samples(&self, teaches_policy: impl Fn(PlayerId) -> bool) -> Vec<Sample> {
        let outcome = self.end.outcome().expect("replays end with the game");
        self.moves
            .iter()
            .map(|replayed| {
                let mover = replayed.position.current_player();
                let mut policy = [0.0; MOVE_SLOTS];
                if teaches_policy(mover) {
                    policy[slot_of(replayed.played)] = 1.0;
                }
                Sample {
                    position: encode(&replayed.position),
                    policy,
                    value: seat_results(&replayed.position, outcome),
                    margin: Some(final_margin(&self.end, mover)),
                }
            })
            .collect()
    }
}

/// Result of every seat of `position`, the mover first.
fn seat_results(position: &Game, outcome: Outcome) -> [f32; MAX_PLAYER_COUNT] {
    let mut results = [0.0; MAX_PLAYER_COUNT];
    for (result, player) in results.iter_mut().zip(seats(position)) {
        *result = result_for(outcome, player);
    }
    results
}

/// 1 win, 0.5 draw, 0 loss.
fn result_for(outcome: Outcome, player: PlayerId) -> f32 {
    match outcome {
        Outcome::Winner(winner) if winner == player => 1.0,
        Outcome::Winner(_) => 0.0,
        Outcome::Draw => 0.5,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse_line;

    const FIXTURE: &str = include_str!("../tests/fixtures/faience-game.jsonl");

    fn fixture() -> FaienceGame {
        parse_line(FIXTURE.trim()).expect("valid record")
    }

    #[test]
    fn replays_to_the_recorded_scores() {
        let replayed = replay(&fixture()).expect("record replays");

        assert_eq!(replayed.moves.len(), 52);
        let scores = [PlayerId::FIRST, PlayerId::SECOND]
            .map(|player| replayed.end.board(player).score().value());
        assert_eq!(scores, [48, 64]);
    }

    #[test]
    fn reports_the_first_illegal_move() {
        let mut record = fixture();
        record.moves[10].action = record.moves[9].action;

        let error = replay(&record).expect_err("a move is replayed twice");

        assert!(
            matches!(
                error,
                ReplayError::Illegal { ply: 11, .. } | ReplayError::OutOfTurn { .. }
            ),
            "{error}"
        );
    }

    #[test]
    fn refuses_an_abandoned_game() {
        let mut record = fixture();
        record.result.finished = false;

        assert_eq!(replay(&record), Err(ReplayError::Unfinished));
    }

    #[test]
    fn detects_a_score_disagreement() {
        let mut record = fixture();
        record.result.scores[0] += 1;

        assert!(matches!(
            replay(&record),
            Err(ReplayError::ScoreMismatch { .. })
        ));
    }

    #[test]
    fn samples_hold_the_played_move_and_the_result() {
        let replayed = replay(&fixture()).expect("record replays");

        let samples = replayed.samples(|_| true);

        assert_eq!(samples.len(), 52);
        let first = &samples[0];
        assert_eq!(first.policy[slot_of(replayed.moves[0].played)], 1.0);
        assert_eq!(first.policy.iter().sum::<f32>(), 1.0);
        // The first player lost 48 to 64.
        assert_eq!(first.value, [0.0, 1.0, 0.0, 0.0]);
        assert_eq!(samples[1].value, [1.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn moves_of_excluded_players_teach_only_the_value() {
        let replayed = replay(&fixture()).expect("record replays");

        let samples = replayed.samples(|mover| mover == PlayerId::SECOND);

        assert_eq!(samples[0].policy.iter().sum::<f32>(), 0.0);
        assert_eq!(samples[0].value[0], 0.0);
        assert_eq!(samples[1].policy.iter().sum::<f32>(), 1.0);
    }
}
