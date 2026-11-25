//! Self-play: the search plays both sides and every position becomes a
//! training sample (search visit shares as policy, the final result mixed
//! with the search's own estimate as value). With a [`PlayoutCap`], only
//! the moves given a full search become samples.
//!
//! With a victim (see [`ConcurrentConfig::victim`]), one seat of each game
//! is a frozen network that the trained one learns to beat: only the other
//! seats' moves become samples.

use std::ops::Range;

use azul_encoding::{MOVE_SLOTS, Position, Sample, encode, final_margin, seats, slot_of};
use azul_engine::{Game, MAX_PLAYER_COUNT, Move, PlayerId};
use azul_mcts::{
    Evaluation, Evaluator, GreedyPolicy, Horizon, LeafRequest, Playout, SearchConfig, SearchReport,
    SearchSession, Value,
};
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::{Rng, SeedableRng};

/// Self-play settings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SelfPlayConfig {
    /// Simulations per move.
    pub iterations: u32,
    /// Opening moves drawn in proportion to visits, for variety; later moves
    /// take the most visited one.
    pub sampled_moves: u32,
    /// Fast searches between the full ones, if any.
    pub playout_cap: Option<PlayoutCap>,
    /// Number of players of each game.
    pub players: PlayerCounts,
}

/// Player counts of self-play games, cycled through by seed: game `seed`
/// has the count at `seed` modulo the number of counts. Repeating a count
/// weights it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlayerCounts {
    counts: [u8; Self::LONGEST],
    len: usize,
}

impl PlayerCounts {
    /// Most counts in a cycle.
    pub const LONGEST: usize = 8;
    /// Two-player games only.
    pub const TWO: Self = Self {
        counts: [2; Self::LONGEST],
        len: 1,
    };

    /// Cycle of `counts`, `None` when empty, longer than [`Self::LONGEST`],
    /// or holding a count outside `2..=4`.
    #[must_use]
    pub fn new(counts: &[u8]) -> Option<Self> {
        let valid = (1..=Self::LONGEST).contains(&counts.len())
            && counts.iter().all(|count| (2..=4).contains(count));
        valid.then(|| {
            let mut cycle = Self {
                len: counts.len(),
                ..Self::TWO
            };
            cycle.counts[..counts.len()].copy_from_slice(counts);
            cycle
        })
    }

    /// Players of game `seed`.
    #[must_use]
    pub const fn of_game(self, seed: u64) -> u8 {
        self.counts[(seed % self.len as u64) as usize]
    }
}

/// Playout cap randomization: each move gets a full search with
/// probability `full_fraction`, otherwise a fast one without root noise
/// that only picks the move. More games for the same budget, and policy
/// targets from full searches only.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlayoutCap {
    /// Simulations of a fast search.
    pub fast_iterations: u32,
    /// Share of moves searched fully, from 0 to 1.
    pub full_fraction: f32,
}

/// Mixed into the game's seed for the draws of [`PlayoutCap`], so that they
/// do not follow the move choices.
const CAP_SEED_SALT: u64 = 0x9E37_79B9_7F4A_7C15;

/// Plays one game against itself and returns one sample per move.
#[must_use]
pub fn play_game(config: SelfPlayConfig, seed: u64) -> Vec<Sample> {
    let policy = GreedyPolicy::new(seed, GreedyPolicy::DEFAULT_EXPLORATION_RATE);
    let mut evaluator = Playout::new(policy, Horizon::Rounds(1));
    let search = SearchConfig {
        iterations: config.iterations,
        ..SearchConfig::default()
    };
    let mut game = SelfPlayGame::new(
        search,
        config.playout_cap,
        config.sampled_moves,
        config.players.of_game(seed),
        seed,
    );
    while let Some(request) = game.request() {
        let evaluation = evaluator.evaluate(request.game, &request.moves);
        game.resolve(&evaluation);
    }
    game.into_samples()
}

/// Settings of [`play_concurrently`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConcurrentConfig {
    /// Full search run before every move.
    pub search: SearchConfig,
    /// Fast searches between the full ones, if any.
    pub playout_cap: Option<PlayoutCap>,
    /// Opening moves drawn in proportion to visits.
    pub sampled_moves: u32,
    /// Games in progress at once, hence the largest batch of leaves.
    pub concurrency: usize,
    /// Number of players of each game.
    pub players: PlayerCounts,
    /// Search of a frozen victim holding seat [`victim_seat`] of each game,
    /// if any: it plays its most visited move and gives no samples.
    pub victim: Option<SearchConfig>,
}

/// Seat of the victim in game `seed` of `players`, turning with the seed
/// so that games of consecutive seeds give the victim every seat.
#[must_use]
pub fn victim_seat(seed: u64, players: u8) -> PlayerId {
    PlayerId::new((seed % u64::from(players)) as u8).expect("seat of the game")
}

/// Whose search asked for a leaf, in a game with a victim.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LeafOwner {
    /// Seat of the victim.
    pub victim: PlayerId,
    /// Whether the victim's own search asked, rather than a trained seat's.
    pub victim_searching: bool,
}

/// Plays the games of `seeds`, `config.concurrency` at a time. The pending
/// leaves of all running games go to `evaluate_batch` together, which must
/// answer them in order, told whose search asked for each when the games
/// have a victim; `on_finished` receives each game as it ends.
pub fn play_concurrently(
    config: ConcurrentConfig,
    mut seeds: Range<u64>,
    mut evaluate_batch: impl FnMut(&[LeafRequest], &[Option<LeafOwner>]) -> Vec<Evaluation>,
    mut on_finished: impl FnMut(u64, Vec<Sample>),
) {
    let start = |seed| {
        let players = config.players.of_game(seed);
        let mut game = SelfPlayGame::new(
            config.search,
            config.playout_cap,
            config.sampled_moves,
            players,
            seed,
        );
        if let Some(search) = config.victim {
            game = game.against(victim_seat(seed, players), search);
        }
        (seed, game)
    };
    let mut running: Vec<(u64, SelfPlayGame)> =
        seeds.by_ref().take(config.concurrency).map(start).collect();
    let mut requests = Vec::with_capacity(config.concurrency);
    let mut owners = Vec::with_capacity(config.concurrency);
    loop {
        requests.clear();
        owners.clear();
        let mut index = 0;
        while index < running.len() {
            if let Some(request) = running[index].1.request() {
                requests.push(request);
                owners.push(running[index].1.owner());
                index += 1;
                continue;
            }
            let (seed, finished) = running.swap_remove(index);
            on_finished(seed, finished.into_samples());
            running.extend(seeds.next().map(start));
        }
        if running.is_empty() {
            return;
        }
        let evaluations = evaluate_batch(&requests, &owners);
        for ((_, game), evaluation) in running.iter_mut().zip(&evaluations) {
            game.resolve(evaluation);
        }
    }
}

/// A position as recorded before its move: encoding, visit shares, players
/// in seat order (the mover first), and the search's value for the mover.
type Visited = (Position, [f32; MOVE_SLOTS], Vec<PlayerId>, f32);

/// One self-play game driven leaf by leaf, so that the leaves of many games
/// can be evaluated together.
#[derive(Debug, Clone)]
pub struct SelfPlayGame {
    search: SearchConfig,
    playout_cap: Option<PlayoutCap>,
    sampled_moves: u32,
    game: Game,
    chooser: ChaCha8Rng,
    /// Draws full or fast searches.
    capper: ChaCha8Rng,
    /// Search of the current position, `None` once the game is over.
    session: Option<SearchSession>,
    /// Whether the current search is a full one.
    full_search: bool,
    moves_played: u32,
    visited: Vec<Visited>,
    /// Seat and search of the victim, if any.
    victim: Option<(PlayerId, SearchConfig)>,
}

impl SelfPlayGame {
    /// Game of `players` and `seed`, searched with `search`, or now and
    /// then with the fast search of `playout_cap`; the first
    /// `sampled_moves` moves are drawn in proportion to visits.
    ///
    /// # Panics
    ///
    /// If `players` is not from 2 to 4.
    #[must_use]
    pub fn new(
        search: SearchConfig,
        playout_cap: Option<PlayoutCap>,
        sampled_moves: u32,
        players: u8,
        seed: u64,
    ) -> Self {
        let mut self_play = Self {
            search,
            playout_cap,
            sampled_moves,
            game: Game::with_players(players, seed).expect("two to four players"),
            chooser: ChaCha8Rng::seed_from_u64(seed),
            capper: ChaCha8Rng::seed_from_u64(seed ^ CAP_SEED_SALT),
            session: None,
            full_search: true,
            moves_played: 0,
            visited: Vec::new(),
            victim: None,
        };
        self_play.start_search(ChaCha8Rng::seed_from_u64(seed));
        self_play
    }

    /// Same game with a frozen victim in `seat`, searching with `search`:
    /// it plays its most visited move and its moves give no samples.
    #[must_use]
    pub fn against(mut self, seat: PlayerId, search: SearchConfig) -> Self {
        self.victim = Some((seat, search));
        let rng = self.session.take().expect("game not started").into_rng();
        self.start_search(rng);
        self
    }

    /// Whose search asks for leaves now, `None` without a victim.
    #[must_use]
    pub fn owner(&self) -> Option<LeafOwner> {
        self.victim.map(|(victim, _)| LeafOwner {
            victim,
            victim_searching: self.victim_to_move(),
        })
    }

    fn victim_to_move(&self) -> bool {
        self.victim
            .is_some_and(|(seat, _)| self.game.current_player() == seat)
    }

    /// Next leaf to evaluate, playing every move whose search is complete;
    /// `None` once the game is over.
    pub fn request(&mut self) -> Option<LeafRequest> {
        loop {
            if let Some(request) = self.session.as_mut()?.request() {
                return Some(request);
            }
            self.play_searched_move();
        }
    }

    /// Answers the last request.
    ///
    /// # Panics
    ///
    /// If no request is pending.
    pub fn resolve(&mut self, evaluation: &Evaluation) {
        self.session
            .as_mut()
            .expect("a leaf was requested")
            .resolve(evaluation);
    }

    /// One sample per move, valued with [`value_targets`].
    ///
    /// # Panics
    ///
    /// If the game is not over.
    #[must_use]
    pub fn into_samples(self) -> Vec<Sample> {
        assert!(
            self.game.outcome().is_some(),
            "samples are taken at the end"
        );
        let result = Value::of_finished(&self.game);
        self.visited
            .into_iter()
            .map(|(position, policy, seats, searched)| {
                let results: Vec<f32> = seats
                    .iter()
                    .map(|&player| result.for_player(player) as f32)
                    .collect();
                Sample {
                    position,
                    policy,
                    value: value_targets(&results, searched),
                    margin: Some(final_margin(&self.game, seats[0])),
                }
            })
            .collect()
    }

    /// Plays the move chosen by the finished search and starts the next one.
    fn play_searched_move(&mut self) {
        let session = self.session.take().expect("a search is running");
        let report = session.report();
        let chosen = if self.moves_played < self.sampled_moves && !self.victim_to_move() {
            sample_by_visits(&report, &mut self.chooser)
        } else {
            report.best_move()
        };
        let Some(chosen) = chosen else {
            return;
        };
        if self.full_search {
            self.visited.push((
                encode(&self.game),
                visit_shares(&report),
                seats(&self.game).collect(),
                report.value() as f32,
            ));
        }
        self.game.play(chosen).expect("search returns legal moves");
        self.moves_played += 1;
        self.start_search(session.into_rng());
    }

    /// Starts the search of the current position, full or fast as drawn.
    fn start_search(&mut self, rng: ChaCha8Rng) {
        if let Some((seat, search)) = self.victim
            && self.game.outcome().is_none()
            && self.game.current_player() == seat
        {
            self.full_search = false;
            self.session = Some(SearchSession::new(search, self.game.clone(), rng));
            return;
        }
        let fast = self
            .playout_cap
            .filter(|cap| unit_draw(&mut self.capper) >= cap.full_fraction);
        self.full_search = fast.is_none();
        let search = match fast {
            Some(cap) => SearchConfig {
                iterations: cap.fast_iterations,
                root_noise: None,
                ..self.search
            },
            None => self.search,
        };
        self.session = Some(SearchSession::new(search, self.game.clone(), rng));
    }
}

/// Value target from the final `result` and the `searched` root value, both
/// for the mover. The result alone is noisy: one lucky draw of tiles decides
/// it, and the network learns which games were won rather than why.
#[must_use]
/// A search value that is not finite, from a network output that overflowed,
/// leaves the result alone rather than poisoning training.
pub fn value_target(result: f32, searched: f32) -> f32 {
    if !searched.is_finite() {
        return result;
    }
    f32::midpoint(result, searched)
}

/// Value targets of every seat, the mover first, from the final `results`
/// of the seats in play and the `searched` root value for the mover (see
/// [`value_target`]). The other seats share what the mover is not expected
/// to win in proportion to their results, evenly when they all lost.
#[must_use]
pub fn value_targets(results: &[f32], searched: f32) -> [f32; MAX_PLAYER_COUNT] {
    let mover = value_target(results[0], searched);
    let others = &results[1..];
    let others_total: f32 = others.iter().sum();
    let mut targets = [0.0; MAX_PLAYER_COUNT];
    targets[0] = mover;
    for (target, &result) in targets[1..].iter_mut().zip(others) {
        let share = if others_total > 0.0 {
            result / others_total
        } else {
            1.0 / others.len() as f32
        };
        *target = share * (1.0 - mover);
    }
    targets
}

/// Uniform draw in `[0, 1)`.
fn unit_draw(rng: &mut ChaCha8Rng) -> f32 {
    (rng.next_u32() >> 8) as f32 / (1 << 24) as f32
}

/// Share of root visits per move slot.
fn visit_shares(report: &SearchReport) -> [f32; MOVE_SLOTS] {
    let total: u32 = report.moves.iter().map(|stats| stats.visits).sum();
    let mut shares = [0.0; MOVE_SLOTS];
    for stats in &report.moves {
        shares[slot_of(stats.candidate)] = stats.visits as f32 / total.max(1) as f32;
    }
    shares
}

/// A root move drawn with probability proportional to its visits.
fn sample_by_visits(report: &SearchReport, chooser: &mut ChaCha8Rng) -> Option<Move> {
    let total: u64 = report
        .moves
        .iter()
        .map(|stats| u64::from(stats.visits))
        .sum();
    if total == 0 {
        return report.best_move();
    }
    let mut rank = chooser.next_u64() % total;
    report.moves.iter().find_map(|stats| {
        let visits = u64::from(stats.visits);
        if rank < visits {
            return Some(stats.candidate);
        }
        rank -= visits;
        None
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const CONFIG: SelfPlayConfig = SelfPlayConfig {
        iterations: 30,
        sampled_moves: 4,
        playout_cap: None,
        players: PlayerCounts::TWO,
    };

    #[test]
    fn policy_targets_are_distributions() {
        for sample in play_game(CONFIG, 1) {
            let total: f32 = sample.policy.iter().sum();

            assert!((total - 1.0).abs() < 1e-4, "policy sums to {total}");
        }
    }

    #[test]
    fn value_target_is_halfway_between_result_and_search() {
        assert!((value_target(1.0, 0.6) - 0.8).abs() < 1e-6);
        assert!((value_target(0.0, 0.6) - 0.3).abs() < 1e-6);
    }

    #[test]
    fn value_target_falls_back_on_the_result_when_the_search_is_not_finite() {
        assert_eq!(value_target(1.0, f32::NAN), 1.0);
        assert_eq!(value_target(0.0, f32::INFINITY), 0.0);
    }

    #[test]
    fn values_mix_the_search_into_the_result() {
        let samples = play_game(CONFIG, 2);

        assert!(
            samples
                .iter()
                .all(|sample| (0.0..=1.0).contains(&sample.value[0]))
        );
        assert!(
            samples
                .iter()
                .any(|sample| ![0.0, 0.5, 1.0].contains(&sample.value[0]))
        );
    }

    #[test]
    fn player_counts_cycle_by_seed() {
        let counts = PlayerCounts::new(&[2, 3, 4]).expect("valid counts");

        let players: Vec<u8> = (0..4).map(|seed| counts.of_game(seed)).collect();

        assert_eq!(players, [2, 3, 4, 2]);
    }

    #[test]
    fn player_counts_outside_two_to_four_are_refused() {
        assert_eq!(PlayerCounts::new(&[]), None);
        assert_eq!(PlayerCounts::new(&[2, 5]), None);
        assert_eq!(PlayerCounts::new(&[2; PlayerCounts::LONGEST + 1]), None);
    }

    #[test]
    fn four_player_games_value_every_seat() {
        let config = SelfPlayConfig {
            players: PlayerCounts::new(&[4]).expect("valid counts"),
            ..CONFIG
        };

        let samples = play_game(config, 6);

        assert!(!samples.is_empty());
        for sample in &samples {
            assert_eq!(sample.position.player_count(), 4);
            assert!((sample.value.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn value_targets_of_two_players_add_up_to_one() {
        let targets = value_targets(&[1.0, 0.0], 0.6);

        for (target, expected) in targets.iter().zip([0.8, 0.2, 0.0, 0.0]) {
            assert!((target - expected).abs() < 1e-6, "{targets:?}");
        }
    }

    #[test]
    fn other_seats_share_the_rest_by_their_results() {
        let targets = value_targets(&[0.0, 0.5, 0.5, 0.0], 0.4);

        let expected = [0.2, 0.4, 0.4, 0.0];
        for (target, expected) in targets.iter().zip(expected) {
            assert!((target - expected).abs() < 1e-6, "{targets:?}");
        }
    }

    #[test]
    fn other_seats_split_the_rest_evenly_when_the_mover_won() {
        let targets = value_targets(&[1.0, 0.0, 0.0], 0.4);

        assert!((targets[1] - 0.15).abs() < 1e-6 && (targets[2] - 0.15).abs() < 1e-6);
        assert_eq!(targets[3], 0.0);
    }

    #[test]
    fn both_sides_are_recorded_with_opposite_results() {
        let samples = play_game(CONFIG, 3);

        let winning = samples
            .iter()
            .filter(|sample| sample.value[0] > 0.5)
            .count();
        let losing = samples
            .iter()
            .filter(|sample| sample.value[0] < 0.5)
            .count();
        assert!(winning > 0 && losing > 0);
    }

    #[test]
    fn both_sides_carry_opposite_final_margins() {
        let margins: Vec<f32> = play_game(CONFIG, 3)
            .iter()
            .map(|sample| sample.margin.expect("self-play knows the final scores"))
            .collect();

        let first = margins[0];
        assert!(first.abs() > 0.0);
        assert!(
            margins
                .iter()
                .all(|margin| (margin - first).abs() < 1e-6 || (margin + first).abs() < 1e-6)
        );
        assert!(margins.iter().any(|margin| (margin + first).abs() < 1e-6));
    }

    const CONCURRENT: ConcurrentConfig = ConcurrentConfig {
        search: SearchConfig::puct(12),
        playout_cap: None,
        sampled_moves: 4,
        concurrency: 3,
        players: PlayerCounts::TWO,
        victim: None,
    };

    /// Deterministic leaf judge: heuristic value, uniform priors.
    fn judge(request: &LeafRequest) -> Evaluation {
        let share = 1.0 / request.moves.len().max(1) as f32;
        Evaluation {
            value: azul_mcts::heuristic::position_value(&request.game),
            priors: vec![share; request.moves.len()],
        }
    }

    /// Finished game of `seed` and the leaves it asked for.
    fn finished(playout_cap: Option<PlayoutCap>, seed: u64) -> (SelfPlayGame, usize) {
        let mut game = SelfPlayGame::new(
            CONCURRENT.search,
            playout_cap,
            CONCURRENT.sampled_moves,
            2,
            seed,
        );
        let mut requests = 0;
        while let Some(request) = game.request() {
            requests += 1;
            game.resolve(&judge(&request));
        }
        (game, requests)
    }

    fn alone(seed: u64) -> Vec<Sample> {
        finished(None, seed).0.into_samples()
    }

    const fn cap(full_fraction: f32) -> Option<PlayoutCap> {
        Some(PlayoutCap {
            fast_iterations: 3,
            full_fraction,
        })
    }

    #[test]
    fn full_searches_follow_the_full_fraction() {
        let (moves, samples) = (0..20).fold((0, 0), |(moves, samples), seed| {
            let (game, _) = finished(cap(0.25), seed);
            (moves + game.moves_played, samples + game.visited.len())
        });

        let share = samples as f32 / moves as f32;
        assert!((0.18..0.32).contains(&share), "full share {share}");
    }

    #[test]
    fn only_full_searches_become_samples() {
        let (game, _) = finished(cap(0.0), 5);

        assert!(game.moves_played > 0);
        assert!(game.into_samples().is_empty());
    }

    #[test]
    fn fast_searches_ask_for_fewer_leaves() {
        let (game, requests) = finished(cap(0.0), 6);

        // One more request per move for the root priors.
        assert!(requests <= game.moves_played as usize * (3 + 1));
    }

    #[test]
    fn always_full_searches_play_as_without_a_cap() {
        assert_eq!(finished(cap(1.0), 7).0.into_samples(), alone(7));
    }

    fn concurrently(seeds: std::ops::Range<u64>) -> (Vec<(u64, Vec<Sample>)>, usize) {
        let mut finished = Vec::new();
        let mut largest_batch = 0;
        play_concurrently(
            CONCURRENT,
            seeds,
            |requests, _| {
                largest_batch = largest_batch.max(requests.len());
                requests.iter().map(judge).collect()
            },
            |seed, samples| finished.push((seed, samples)),
        );
        (finished, largest_batch)
    }

    #[test]
    fn concurrent_games_match_games_played_alone() {
        let (mut finished, _) = concurrently(10..17);
        finished.sort_by_key(|(seed, _)| *seed);

        let seeds: Vec<u64> = finished.iter().map(|(seed, _)| *seed).collect();
        assert_eq!(seeds, (10..17).collect::<Vec<_>>());
        for (seed, samples) in finished {
            assert_eq!(samples, alone(seed), "seed {seed}");
        }
    }

    #[test]
    fn batches_never_exceed_the_concurrency() {
        let (_, largest_batch) = concurrently(0..7);

        assert_eq!(largest_batch, CONCURRENT.concurrency);
    }

    /// Games of `seeds` against a victim, with whose search asked for
    /// every leaf and the mover of each leaf.
    fn against_victim(seeds: std::ops::Range<u64>) -> (Vec<(u64, Vec<Sample>)>, Vec<LeafOwner>) {
        let mut finished = Vec::new();
        let mut owners_seen = Vec::new();
        let config = ConcurrentConfig {
            victim: Some(SearchConfig::puct(5)),
            ..CONCURRENT
        };
        play_concurrently(
            config,
            seeds,
            |requests, owners| {
                owners_seen.extend(owners.iter().map(|owner| owner.expect("game has a victim")));
                requests.iter().map(judge).collect()
            },
            |seed, samples| finished.push((seed, samples)),
        );
        (finished, owners_seen)
    }

    #[test]
    fn victim_seat_turns_with_the_seed() {
        assert_eq!(victim_seat(4, 2), PlayerId::FIRST);
        assert_eq!(victim_seat(5, 2), PlayerId::SECOND);
    }

    #[test]
    fn only_the_trained_seat_gives_samples() {
        for seed in 0..4 {
            let mut game = SelfPlayGame::new(CONCURRENT.search, None, 0, 2, seed)
                .against(victim_seat(seed, 2), SearchConfig::puct(5));
            let mut trained_moves = 0;
            let mut searching = None;
            while let Some(request) = game.request() {
                let owner = game.owner().expect("game has a victim");
                if searching != Some(game.moves_played) && !owner.victim_searching {
                    trained_moves += 1;
                }
                searching = Some(game.moves_played);
                game.resolve(&judge(&request));
            }

            assert_eq!(game.visited.len(), trained_moves, "seed {seed}");
            assert!(trained_moves < game.moves_played as usize);
        }
    }

    #[test]
    fn both_searches_ask_for_leaves() {
        let (_, owners) = against_victim(0..2);

        assert!(owners.iter().any(|owner| owner.victim_searching));
        assert!(owners.iter().any(|owner| !owner.victim_searching));
    }

    #[test]
    fn victim_searches_with_its_own_settings() {
        let mut game = SelfPlayGame::new(CONCURRENT.search, None, 0, 2, 9)
            .against(PlayerId::FIRST, SearchConfig::puct(2));
        let mut victim_leaves = 0;
        while let Some(request) = game.request() {
            if game.owner().is_some_and(|owner| owner.victim_searching) {
                victim_leaves += 1;
            }
            game.resolve(&judge(&request));
        }
        let (alone, all_leaves) = finished(None, 9);

        assert!(victim_leaves > 0);
        assert!(victim_leaves < all_leaves / 2);
        assert!(game.into_samples().len() < alone.into_samples().len());
    }

    #[test]
    fn same_seed_gives_same_samples() {
        assert_eq!(play_game(CONFIG, 4), play_game(CONFIG, 4));
    }
}
