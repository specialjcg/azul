//! A search driven from outside, one leaf at a time, so that the leaves of
//! many searches can be evaluated together.

use azul_engine::{Game, Move};
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::Rng;

use crate::search::{MoveStats, Rivalry, SearchConfig, SearchReport, Selection};
use crate::tree::{Edge, NodeId, Tree};
use crate::{Evaluation, Value};

/// Value assumed for a move never played, between a loss and a win.
const UNVISITED_VALUE: f64 = 0.5;

/// A position the search waits to have evaluated.
#[derive(Debug, Clone, PartialEq)]
pub struct LeafRequest {
    /// The position, determinized; it may be consumed freely.
    pub game: Game,
    /// Its moves inside the tree (empty at the end of a round).
    pub moves: Vec<Move>,
}

/// Which node the pending evaluation belongs to.
#[derive(Debug, Clone, Copy)]
enum Pending {
    /// The root, evaluated once for its priors.
    RootPriors,
    /// A leaf reached by a simulation.
    Leaf(NodeId),
}

/// One search over `root`: ask for a leaf with [`SearchSession::request`],
/// answer with [`SearchSession::resolve`], until no leaf is requested.
#[derive(Debug, Clone)]
pub struct SearchSession {
    config: SearchConfig,
    root: Game,
    tree: Tree,
    rng: ChaCha8Rng,
    simulations: u32,
    needs_root_priors: bool,
    pending: Option<Pending>,
}

impl SearchSession {
    /// Search of `root` whose determinizations are drawn from `rng`.
    #[must_use]
    pub fn new(config: SearchConfig, root: Game, rng: ChaCha8Rng) -> Self {
        let root_moves = root.legal_moves();
        let needs_root_priors = config.selection == Selection::Puct && !root_moves.is_empty();
        let simulations = if root_moves.is_empty() {
            config.iterations
        } else {
            0
        };
        Self {
            config,
            root,
            tree: Tree::new(root_moves),
            rng,
            simulations,
            needs_root_priors,
            pending: None,
        }
    }

    /// Next position to evaluate, `None` once every simulation is done.
    ///
    /// # Panics
    ///
    /// If the previous request has not been resolved.
    pub fn request(&mut self) -> Option<LeafRequest> {
        assert!(self.pending.is_none(), "previous leaf not resolved");
        if self.needs_root_priors {
            self.pending = Some(Pending::RootPriors);
            let moves = self.edge_moves(Tree::ROOT);
            return Some(LeafRequest {
                game: self.root.clone(),
                moves,
            });
        }
        if self.simulations >= self.config.iterations {
            return None;
        }
        let mut game = self.root.clone();
        game.reseed(self.rng.next_u64());
        let leaf = descend(&self.config, &mut self.tree, &mut game);
        self.pending = Some(Pending::Leaf(leaf));
        Some(LeafRequest {
            game,
            moves: self.edge_moves(leaf),
        })
    }

    /// Answers the last request.
    ///
    /// # Panics
    ///
    /// If no request is pending.
    pub fn resolve(&mut self, evaluation: &Evaluation) {
        match self.pending.take().expect("a leaf was requested") {
            Pending::RootPriors => {
                let priors = match self.config.root_noise {
                    Some(noise) => noise.mix(&evaluation.priors, &mut self.rng),
                    None => evaluation.priors.clone(),
                };
                self.tree.set_priors(Tree::ROOT, &priors);
                self.needs_root_priors = false;
            }
            Pending::Leaf(leaf) => {
                self.tree.set_priors(leaf, &evaluation.priors);
                let value = perceived(self.config.rivalry, &self.root, evaluation.value);
                backpropagate(&mut self.tree, leaf, value);
                self.simulations += 1;
            }
        }
    }

    /// Root statistics so far.
    #[must_use]
    pub fn report(&self) -> SearchReport {
        report(&self.tree)
    }

    /// Gives back the determinization generator, to continue its sequence.
    #[must_use]
    pub fn into_rng(self) -> ChaCha8Rng {
        self.rng
    }

    fn edge_moves(&self, node: NodeId) -> Vec<Move> {
        self.tree
            .node(node)
            .edges
            .iter()
            .map(|edge| edge.candidate)
            .collect()
    }
}

/// Follows the selection rule down to an unplayed edge, which is expanded,
/// or to a node without moves (end of round or game).
fn descend(config: &SearchConfig, tree: &mut Tree, game: &mut Game) -> NodeId {
    let round = game.round();
    let mut node = Tree::ROOT;
    loop {
        let Some(edge_index) = next_edge(config, tree, node) else {
            return node;
        };
        let edge = tree.node(node).edges[edge_index];
        let Some(child) = edge.child else {
            return expand(tree, node, edge_index, game, round);
        };
        game.play(edge.candidate)
            .expect("tree moves stay legal within a round");
        node = child;
    }
}

fn next_edge(config: &SearchConfig, tree: &Tree, node: NodeId) -> Option<usize> {
    match config.selection {
        Selection::Uct => uct_edge(config.exploration, tree, node),
        Selection::Puct => puct_edge(config.exploration, tree, node),
    }
}

/// Last unplayed edge if any, else the best upper confidence bound.
fn uct_edge(exploration: f64, tree: &Tree, node: NodeId) -> Option<usize> {
    let parent = tree.node(node);
    if let Some(unplayed) = parent.edges.iter().rposition(|edge| edge.child.is_none()) {
        return Some(unplayed);
    }
    let log_parent_visits = f64::from(parent.visits.max(1)).ln();
    let upper_bound = |child: NodeId| {
        let child_node = tree.node(child);
        let visits = f64::from(child_node.visits.max(1));
        child_node.total_value / visits + exploration * (log_parent_visits / visits).sqrt()
    };
    // Tried order, as `max_by` keeps the last of equal scores.
    parent
        .edges
        .iter()
        .enumerate()
        .rev()
        .filter_map(|(index, edge)| edge.child.map(|child| (index, upper_bound(child))))
        .max_by(|left, right| left.1.total_cmp(&right.1))
        .map(|(index, _)| index)
}

/// Edge maximizing mean value plus prior-weighted exploration.
fn puct_edge(exploration: f64, tree: &Tree, node: NodeId) -> Option<usize> {
    let parent = tree.node(node);
    let exploration_scale = exploration * f64::from(parent.visits).sqrt();
    let score = |edge: &Edge| {
        let (mean_value, visits) = edge.child.map_or((UNVISITED_VALUE, 0.0), |child| {
            let child_node = tree.node(child);
            let visits = f64::from(child_node.visits);
            (child_node.total_value / visits.max(1.0), visits)
        });
        mean_value + exploration_scale * f64::from(edge.prior) / (1.0 + visits)
    };
    parent
        .edges
        .iter()
        .enumerate()
        .max_by(|left, right| score(left.1).total_cmp(&score(right.1)))
        .map(|(index, _)| index)
}

/// Plays `candidate` and adds the resulting node. The tree stops at the end
/// of the round: what follows depends on the draw, left to the evaluator.
fn expand(
    tree: &mut Tree,
    parent: NodeId,
    edge_index: usize,
    game: &mut Game,
    round: u8,
) -> NodeId {
    let mover = game.current_player();
    let candidate = tree.node(parent).edges[edge_index].candidate;
    game.play(candidate).expect("edge moves are legal");
    let next_moves = if game.round() == round {
        game.legal_moves()
    } else {
        Vec::new()
    };
    tree.add_child(parent, edge_index, mover, next_moves)
}

/// `value` as the players of `root` are assumed to see it.
fn perceived(rivalry: Rivalry, root: &Game, value: Value) -> Value {
    match rivalry {
        Rivalry::MaxN => value,
        Rivalry::Paranoid => value.against(root.current_player(), root.players()),
    }
}

fn backpropagate(tree: &mut Tree, leaf: NodeId, value: Value) {
    let mut current = Some(leaf);
    while let Some(id) = current {
        let node = tree.node_mut(id);
        node.visits += 1;
        if let Some((_, mover)) = node.arrival {
            node.total_value += value.for_player(mover);
        }
        current = node.parent;
    }
}

fn report(tree: &Tree) -> SearchReport {
    let root = tree.node(Tree::ROOT);
    // Last to first: the order in which the moves were first tried.
    let moves = root
        .edges
        .iter()
        .rev()
        .filter_map(|edge| edge.child.map(|child| (child, edge.prior)))
        .map(|(child, prior)| {
            let node = tree.node(child);
            let (candidate, _) = node.arrival.expect("children have an arrival move");
            MoveStats {
                candidate,
                visits: node.visits,
                mean_value: node.total_value / f64::from(node.visits.max(1)),
                prior,
            }
        })
        .collect();
    SearchReport { moves }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RootNoise;
    use azul_engine::PlayerId;
    use rand_chacha::rand_core::SeedableRng;

    const ITERATIONS: u32 = 20;

    fn session(selection: Selection) -> SearchSession {
        let config = SearchConfig {
            iterations: ITERATIONS,
            selection,
            ..SearchConfig::default()
        };
        SearchSession::new(config, Game::new(3), ChaCha8Rng::seed_from_u64(4))
    }

    fn neutral(request: &LeafRequest) -> Evaluation {
        let share = 1.0 / request.moves.len().max(1) as f32;
        Evaluation {
            value: Value::for_first_player(0.5),
            priors: vec![share; request.moves.len()],
        }
    }

    /// Answers every request; returns how many there were.
    fn run(session: &mut SearchSession) -> u32 {
        let mut requests = 0;
        while let Some(request) = session.request() {
            session.resolve(&neutral(&request));
            requests += 1;
        }
        requests
    }

    #[test]
    fn uct_requests_one_leaf_per_iteration() {
        assert_eq!(run(&mut session(Selection::Uct)), ITERATIONS);
    }

    #[test]
    fn puct_first_requests_the_root_then_one_leaf_per_iteration() {
        let mut search = session(Selection::Puct);
        let root = search.request().expect("root is requested");

        assert_eq!(root.game, Game::new(3));
        assert_eq!(root.moves, Game::new(3).legal_moves());
        search.resolve(&neutral(&root));
        assert_eq!(run(&mut search), ITERATIONS);
    }

    #[test]
    fn report_counts_every_resolved_simulation() {
        let mut search = session(Selection::Puct);
        run(&mut search);

        let visits: u32 = search.report().moves.iter().map(|stats| stats.visits).sum();
        assert_eq!(visits, ITERATIONS);
    }

    /// Root moves the search tried, in the order it tried them.
    fn tried_moves(root_noise: Option<RootNoise>) -> Vec<Move> {
        let config = SearchConfig {
            root_noise,
            ..SearchConfig::puct(ITERATIONS)
        };
        let mut search = SearchSession::new(config, Game::new(3), ChaCha8Rng::seed_from_u64(4));
        run(&mut search);
        search
            .report()
            .moves
            .iter()
            .map(|stats| stats.candidate)
            .collect()
    }

    #[test]
    fn root_noise_steers_the_search_away_from_uniform_priors() {
        assert_ne!(tried_moves(Some(RootNoise::ALPHA_ZERO)), tried_moves(None));
    }

    #[test]
    #[should_panic(expected = "previous leaf not resolved")]
    fn refuses_a_second_request_before_resolution() {
        let mut search = session(Selection::Uct);
        let _first = search.request();
        let _second = search.request();
    }

    fn three_player_root() -> Game {
        let mut game = Game::with_players(3, 5).expect("valid player count");
        let opening = game.legal_moves()[0];
        game.play(opening).expect("legal move");
        game
    }

    #[test]
    fn max_n_keeps_each_player_share() {
        let value = Value::from_shares([0.2, 0.5, 0.3, 0.0]);

        assert_eq!(perceived(Rivalry::MaxN, &three_player_root(), value), value);
    }

    #[test]
    fn paranoid_opponents_play_against_the_root_player() {
        let root = three_player_root();
        let value = Value::from_shares([0.2, 0.7, 0.1, 0.0]);

        let seen = perceived(Rivalry::Paranoid, &root, value);

        assert_eq!(root.current_player(), PlayerId::SECOND);
        assert!((seen.for_player(PlayerId::SECOND) - 0.7).abs() < 1e-12);
        assert!((seen.for_player(PlayerId::FIRST) - 0.3).abs() < 1e-12);
    }

    #[test]
    fn four_player_search_spends_every_iteration() {
        let game = Game::with_players(4, 6).expect("valid player count");
        let config = SearchConfig {
            iterations: ITERATIONS,
            ..SearchConfig::default()
        };
        let mut search = SearchSession::new(config, game, ChaCha8Rng::seed_from_u64(7));

        assert_eq!(run(&mut search), ITERATIONS);
    }
}
