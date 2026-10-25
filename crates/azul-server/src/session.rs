//! Network sessions: a room of seats, each held by a human through a secret
//! token or played by the AI, around one game.

use std::ops::RangeInclusive;
use std::time::{Duration, Instant};

use azul_engine::{Game, Move, PlayerId};
use serde::{Deserialize, Serialize};

use crate::auth::Account;
use crate::view::GameView;

/// Seats a session may have: one per player of the game.
pub const SEATS: RangeInclusive<usize> = 2..=4;

/// Inactivity after which a session is dropped.
pub const IDLE_TIMEOUT: Duration = Duration::from_secs(30 * 60);

/// Who plays a seat.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SeatKind {
    /// A player who joins with the session code.
    Human,
    /// The network, playing as soon as it is its turn.
    Ai,
}

/// Why a session refused a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum SessionError {
    /// Not two to four seats, or no human among them.
    #[error("a session needs two to four seats, at least one human")]
    BadSeats,
    /// Every human seat is taken.
    #[error("no free seat")]
    NoFreeSeat,
    /// The token holds no seat of this session.
    #[error("unknown seat token")]
    UnknownToken,
    /// The game has not started: some human seat is free or not ready.
    #[error("game not started")]
    NotStarted,
    /// Another seat is to move.
    #[error("not your turn")]
    NotYourTurn,
    /// The move is not legal in the current position.
    #[error("illegal move")]
    IllegalMove,
}

#[derive(Debug, Clone)]
struct Seat {
    kind: SeatKind,
    /// Token of the human holding the seat.
    token: Option<String>,
    /// Account of that human, `None` for a guest.
    account: Option<Account>,
    ready: bool,
}

impl Seat {
    const fn is_free(&self) -> bool {
        matches!(self.kind, SeatKind::Human) && self.token.is_none()
    }

    const fn is_waited(&self) -> bool {
        matches!(self.kind, SeatKind::Human) && !self.ready
    }
}

/// A move the AI has to search: the position, and the version it was
/// taken at, so that a stale answer is dropped.
#[derive(Debug, Clone)]
pub struct AiJob {
    /// Position to search.
    pub game: Game,
    /// Version of the session when the job was taken.
    pub version: u64,
}

/// One room: its seats, its game once every human is ready, and a version
/// that grows with every change, for clients polling it.
#[derive(Debug, Clone)]
pub struct Session {
    seats: Vec<Seat>,
    simulations: u32,
    game: Option<Game>,
    version: u64,
    last_activity: Instant,
}

impl Session {
    /// Session of `kinds`, whose first human seat goes to the creator under
    /// `token`, logged in as `account` or a guest.
    ///
    /// # Errors
    ///
    /// [`SessionError::BadSeats`] unless there are two to four seats with
    /// a human among them.
    pub fn new(
        kinds: &[SeatKind],
        simulations: u32,
        token: String,
        account: Option<Account>,
        now: Instant,
    ) -> Result<(Self, usize), SessionError> {
        if !SEATS.contains(&kinds.len()) || !kinds.contains(&SeatKind::Human) {
            return Err(SessionError::BadSeats);
        }
        let mut session = Self {
            seats: kinds
                .iter()
                .map(|&kind| Seat {
                    kind,
                    token: None,
                    account: None,
                    ready: false,
                })
                .collect(),
            simulations,
            game: None,
            version: 0,
            last_activity: now,
        };
        let seat = session.join(token, account, now)?;
        Ok((session, seat))
    }

    /// Gives the first free human seat to `token`, logged in as `account` or
    /// a guest.
    ///
    /// # Errors
    ///
    /// [`SessionError::NoFreeSeat`] when every human seat is taken.
    pub fn join(
        &mut self,
        token: String,
        account: Option<Account>,
        now: Instant,
    ) -> Result<usize, SessionError> {
        let seat = self
            .seats
            .iter()
            .position(Seat::is_free)
            .ok_or(SessionError::NoFreeSeat)?;
        self.seats[seat].token = Some(token);
        self.seats[seat].account = account;
        self.touch(now);
        Ok(seat)
    }

    /// Marks the seat of `token` ready; the last one starts the game dealt
    /// from `seed`.
    ///
    /// # Errors
    ///
    /// [`SessionError::UnknownToken`] if `token` holds no seat.
    pub fn ready(&mut self, token: &str, seed: u64, now: Instant) -> Result<(), SessionError> {
        let seat = self.seat_of(token)?;
        self.seats[seat].ready = true;
        if self.game.is_none() && !self.seats.iter().any(Seat::is_waited) {
            self.game = Some(self.deal(seed));
        }
        self.touch(now);
        Ok(())
    }

    /// Plays `chosen` for the seat of `token`.
    ///
    /// # Errors
    ///
    /// When `token` holds no seat, before the game starts, out of turn, or
    /// for an illegal move.
    pub fn play(&mut self, token: &str, chosen: Move, now: Instant) -> Result<(), SessionError> {
        let seat = self.seat_of(token)?;
        let game = self.game.as_mut().ok_or(SessionError::NotStarted)?;
        if seat_index(game.current_player()) != seat {
            return Err(SessionError::NotYourTurn);
        }
        game.play(chosen).map_err(|_| SessionError::IllegalMove)?;
        self.touch(now);
        Ok(())
    }

    /// Deals a new game from `seed`, at the request of the seat of `token`.
    ///
    /// # Errors
    ///
    /// When `token` holds no seat, or before the first game starts.
    pub fn restart(&mut self, token: &str, seed: u64, now: Instant) -> Result<(), SessionError> {
        self.seat_of(token)?;
        if self.game.is_none() {
            return Err(SessionError::NotStarted);
        }
        self.game = Some(self.deal(seed));
        self.touch(now);
        Ok(())
    }

    /// The search the AI owes, if one of its seats is to move.
    #[must_use]
    pub fn ai_job(&self) -> Option<AiJob> {
        let game = self.game.as_ref()?;
        game.outcome().is_none().then_some(())?;
        let seat = &self.seats[seat_index(game.current_player())];
        (seat.kind == SeatKind::Ai).then(|| AiJob {
            game: game.clone(),
            version: self.version,
        })
    }

    /// Plays the AI's answer to the job taken at `version`; false, playing
    /// nothing, if the session changed since.
    pub fn play_ai(&mut self, version: u64, chosen: Move, now: Instant) -> bool {
        if version != self.version || self.ai_job().is_none() {
            return false;
        }
        let game = self.game.as_mut().expect("the AI has a game to play");
        if game.play(chosen).is_err() {
            return false;
        }
        self.touch(now);
        true
    }

    /// Simulations of the AI's searches.
    #[must_use]
    pub const fn simulations(&self) -> u32 {
        self.simulations
    }

    /// Whether nothing happened for [`IDLE_TIMEOUT`].
    #[must_use]
    pub fn is_idle(&self, now: Instant) -> bool {
        now.duration_since(self.last_activity) >= IDLE_TIMEOUT
    }

    /// What every client sees.
    #[must_use]
    pub fn view(&self) -> SessionView {
        SessionView {
            seats: self
                .seats
                .iter()
                .map(|seat| SeatView {
                    kind: seat.kind,
                    taken: seat.kind == SeatKind::Ai || seat.token.is_some(),
                    ready: seat.kind == SeatKind::Ai || seat.ready,
                    name: seat
                        .account
                        .as_ref()
                        .map(|account| account.username.clone()),
                })
                .collect(),
            game: self.game.as_ref().map(|game| GameView::new(0, game)),
            version: self.version,
        }
    }

    /// A game of one player per seat, dealt from `seed`.
    fn deal(&self, seed: u64) -> Game {
        u8::try_from(self.seats.len())
            .ok()
            .and_then(|players| Game::with_players(players, seed))
            .expect("sessions hold two to four seats")
    }

    fn seat_of(&self, token: &str) -> Result<usize, SessionError> {
        self.seats
            .iter()
            .position(|seat| seat.token.as_deref() == Some(token))
            .ok_or(SessionError::UnknownToken)
    }

    fn touch(&mut self, now: Instant) {
        self.version += 1;
        self.last_activity = now;
    }
}

/// Seat of `player`: 0 for the first player.
const fn seat_index(player: PlayerId) -> usize {
    player.index()
}

/// A session as clients see it, tokens left out.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SessionView {
    /// Seats in playing order.
    pub seats: Vec<SeatView>,
    /// The game, once every human is ready; its `id` is unused.
    pub game: Option<GameView>,
    /// Grows with every change.
    pub version: u64,
}

/// One seat as clients see it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SeatView {
    /// Who plays it.
    pub kind: SeatKind,
    /// Held by a human, or played by the AI.
    pub taken: bool,
    /// Ready to start, always for the AI.
    pub ready: bool,
    /// Account name of the human holding it, `None` for a guest or the AI.
    pub name: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    const HUMANS: [SeatKind; 2] = [SeatKind::Human, SeatKind::Human];

    fn started(now: Instant) -> Session {
        let (mut session, _) =
            Session::new(&HUMANS, 50, "a".into(), None, now).expect("valid seats");
        session.join("b".into(), None, now).expect("a free seat");
        session.ready("a", 7, now).expect("seated");
        session.ready("b", 7, now).expect("seated");
        session
    }

    fn first_move(session: &Session) -> Move {
        session.game.as_ref().expect("started").legal_moves()[0]
    }

    #[test]
    fn sessions_need_two_to_four_seats_and_a_human() {
        let now = Instant::now();
        for kinds in [
            &[SeatKind::Human][..],
            &[
                SeatKind::Human,
                SeatKind::Ai,
                SeatKind::Ai,
                SeatKind::Ai,
                SeatKind::Ai,
            ],
            &[SeatKind::Ai, SeatKind::Ai],
        ] {
            assert_eq!(
                Session::new(kinds, 50, "a".into(), None, now).err(),
                Some(SessionError::BadSeats)
            );
        }
    }

    #[test]
    fn a_session_of_three_deals_a_three_player_game() {
        let now = Instant::now();
        let kinds = [SeatKind::Human, SeatKind::Ai, SeatKind::Ai];
        let (mut session, _) = Session::new(&kinds, 50, "a".into(), None, now).expect("valid");

        session.ready("a", 7, now).expect("seated");
        session.restart("a", 8, now).expect("seated");

        let game = session.game.as_ref().expect("started");
        assert_eq!(game.player_count(), 3);
        assert_eq!(session.view().seats.len(), 3);
    }

    #[test]
    fn creator_takes_the_first_human_seat() {
        let kinds = [SeatKind::Ai, SeatKind::Human];

        let (_, seat) = Session::new(&kinds, 50, "a".into(), None, Instant::now()).expect("valid");

        assert_eq!(seat, 1);
    }

    #[test]
    fn a_full_session_refuses_newcomers() {
        let now = Instant::now();
        let kinds = [SeatKind::Human, SeatKind::Ai];
        let (mut session, _) = Session::new(&kinds, 50, "a".into(), None, now).expect("valid");

        assert_eq!(
            session.join("b".into(), None, now),
            Err(SessionError::NoFreeSeat)
        );
    }

    #[test]
    fn the_game_waits_for_every_human() {
        let now = Instant::now();
        let (mut session, _) = Session::new(&HUMANS, 50, "a".into(), None, now).expect("valid");
        session.ready("a", 7, now).expect("seated");
        assert!(session.view().game.is_none());

        session.join("b".into(), None, now).expect("a free seat");
        session.ready("b", 7, now).expect("seated");

        assert!(session.view().game.is_some());
    }

    #[test]
    fn moves_out_of_turn_are_refused() {
        let now = Instant::now();
        let mut session = started(now);
        let chosen = first_move(&session);

        assert_eq!(
            session.play("b", chosen, now),
            Err(SessionError::NotYourTurn)
        );
        assert_eq!(session.play("a", chosen, now), Ok(()));
    }

    #[test]
    fn unknown_tokens_are_refused() {
        let now = Instant::now();
        let mut session = started(now);
        let chosen = first_move(&session);

        assert_eq!(
            session.play("c", chosen, now),
            Err(SessionError::UnknownToken)
        );
        assert_eq!(session.ready("c", 1, now), Err(SessionError::UnknownToken));
    }

    #[test]
    fn every_move_raises_the_version() {
        let now = Instant::now();
        let mut session = started(now);
        let before = session.view().version;

        session.play("a", first_move(&session), now).expect("legal");
        let after_first = session.view().version;
        session.play("b", first_move(&session), now).expect("legal");

        assert!(after_first > before);
        assert!(session.view().version > after_first);
    }

    #[test]
    fn the_ai_owes_a_move_on_its_turn_only() {
        let now = Instant::now();
        let kinds = [SeatKind::Human, SeatKind::Ai];
        let (mut session, _) = Session::new(&kinds, 50, "a".into(), None, now).expect("valid");
        session.ready("a", 7, now).expect("seated");
        assert!(session.ai_job().is_none());

        session.play("a", first_move(&session), now).expect("legal");
        let job = session.ai_job().expect("the AI is to move");

        assert!(session.play_ai(job.version, job.game.legal_moves()[0], now));
        assert!(session.ai_job().is_none());
    }

    #[test]
    fn stale_ai_answers_are_dropped() {
        let now = Instant::now();
        let kinds = [SeatKind::Ai, SeatKind::Human];
        let (mut session, _) = Session::new(&kinds, 50, "a".into(), None, now).expect("valid");
        session.ready("a", 7, now).expect("seated");
        let job = session.ai_job().expect("the AI starts");

        session.restart("a", 8, now).expect("seated");

        assert!(!session.play_ai(job.version, job.game.legal_moves()[0], now));
    }

    #[test]
    fn sessions_idle_after_the_timeout() {
        let now = Instant::now();
        let session = started(now);

        assert!(!session.is_idle(now + IDLE_TIMEOUT / 2));
        assert!(session.is_idle(now + IDLE_TIMEOUT));
    }

    #[test]
    fn the_view_hides_tokens_and_shows_ai_seats_ready() {
        let now = Instant::now();
        let kinds = [SeatKind::Human, SeatKind::Ai];
        let (session, _) = Session::new(&kinds, 50, "secret".into(), None, now).expect("valid");

        let view = session.view();

        assert!(
            !serde_json::to_string(&view)
                .expect("json")
                .contains("secret")
        );
        assert_eq!(
            view.seats[1],
            SeatView {
                kind: SeatKind::Ai,
                taken: true,
                ready: true,
                name: None
            }
        );
    }

    fn account(username: &str) -> Account {
        Account {
            id: format!("id-{username}"),
            username: username.to_owned(),
        }
    }

    #[test]
    fn a_seat_taken_by_an_account_shows_its_name_only() {
        let now = Instant::now();
        let (mut session, _) =
            Session::new(&HUMANS, 50, "a".into(), Some(account("ann")), now).expect("valid");
        session.join("b".into(), None, now).expect("a free seat");

        let view = session.view();

        let names: Vec<_> = view.seats.iter().map(|seat| seat.name.as_deref()).collect();
        assert_eq!(names, [Some("ann"), None]);
        assert!(
            !serde_json::to_string(&view)
                .expect("json")
                .contains("id-ann")
        );
    }
}
