use azul_engine::{Game, Move};
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::{Rng, SeedableRng};

use crate::tree::{Edge, NodeId, Tree};
use crate::{Evaluator, Value};

/// Value assumed for a move never played, between a loss and a win.
const UNVISITED_VALUE: f64 = 0.5;

/// How the search picks the move to follow at each node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Selection {
    /// Try every move once, then upper confidence bound. Ignores priors.
    #[default]
    Uct,
    /// AlphaZero rule: value plus exploration weighted by the move prior.
    Puct,
}

/// Tunable search parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SearchConfig {
    /// Number of simulations per move.
    pub iterations: u32,
    /// Exploration constant of the selection rule.
    pub exploration: f64,
    /// Selection rule.
    pub selection: Selection,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            iterations: 1_000,
            exploration: std::f64::consts::SQRT_2,
            selection: Selection::Uct,
        }
    }
}

/// Root statistics of one candidate move.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoveStats {
    /// The candidate move.
    pub candidate: Move,
    /// Simulations that went through it.
    pub visits: u32,
    /// Mean result for the player to move, in `0.0..=1.0`.
    pub mean_value: f64,
}

/// Outcome of one search: statistics of every root move.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SearchReport {
    /// One entry per explored root move.
    pub moves: Vec<MoveStats>,
}

impl SearchReport {
    /// Most visited move, `None` if no move was explored.
    #[must_use]
    pub fn best_move(&self) -> Option<Move> {
        self.moves
            .iter()
            .max_by_key(|stats| stats.visits)
            .map(|stats| stats.candidate)
    }
}

/// UCT search with determinized chance (see the crate documentation).
#[derive(Debug, Clone)]
pub struct Mcts<E> {
    config: SearchConfig,
    evaluator: E,
    rng: ChaCha8Rng,
}

impl<E: Evaluator> Mcts<E> {
    /// Search whose determinizations are drawn from `seed`.
    #[must_use]
    pub fn new(config: SearchConfig, evaluator: E, seed: u64) -> Self {
        Self {
            config,
            evaluator,
            rng: ChaCha8Rng::seed_from_u64(seed),
        }
    }

    /// Runs `config.iterations` simulations from `game`.
    pub fn search(&mut self, game: &Game) -> SearchReport {
        let root_moves = game.legal_moves();
        if root_moves.is_empty() {
            return SearchReport::default();
        }
        let mut tree = Tree::new(root_moves.clone());
        if self.config.selection == Selection::Puct {
            let root_evaluation = self.evaluator.evaluate(game.clone(), &root_moves);
            tree.set_priors(Tree::ROOT, &root_evaluation.priors);
        }
        for _ in 0..self.config.iterations {
            self.simulate(&mut tree, game);
        }
        report(&tree)
    }

    /// One iteration: determinize, walk down the tree, evaluate, back up.
    fn simulate(&mut self, tree: &mut Tree, root_game: &Game) {
        let mut game = root_game.clone();
        game.reseed(self.rng.next_u64());
        let leaf = self.descend(tree, &mut game);
        let leaf_moves: Vec<Move> = tree
            .node(leaf)
            .edges
            .iter()
            .map(|edge| edge.candidate)
            .collect();
        let evaluation = self.evaluator.evaluate(game, &leaf_moves);
        tree.set_priors(leaf, &evaluation.priors);
        backpropagate(tree, leaf, evaluation.value);
    }

    /// Follows the selection rule down to an unplayed edge, which is expanded,
    /// or to a node without moves (end of round or game).
    fn descend(&self, tree: &mut Tree, game: &mut Game) -> NodeId {
        let round = game.round();
        let mut node = Tree::ROOT;
        loop {
            let Some(edge_index) = self.next_edge(tree, node) else {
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

    fn next_edge(&self, tree: &Tree, node: NodeId) -> Option<usize> {
        match self.config.selection {
            Selection::Uct => self.uct_edge(tree, node),
            Selection::Puct => self.puct_edge(tree, node),
        }
    }

    /// Last unplayed edge if any, else the best upper confidence bound.
    fn uct_edge(&self, tree: &Tree, node: NodeId) -> Option<usize> {
        let parent = tree.node(node);
        if let Some(unplayed) = parent.edges.iter().rposition(|edge| edge.child.is_none()) {
            return Some(unplayed);
        }
        let log_parent_visits = f64::from(parent.visits.max(1)).ln();
        let upper_bound = |child: NodeId| {
            let child_node = tree.node(child);
            let visits = f64::from(child_node.visits.max(1));
            child_node.total_value / visits
                + self.config.exploration * (log_parent_visits / visits).sqrt()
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
    fn puct_edge(&self, tree: &Tree, node: NodeId) -> Option<usize> {
        let parent = tree.node(node);
        let exploration_scale = self.config.exploration * f64::from(parent.visits).sqrt();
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
        .filter_map(|edge| edge.child)
        .map(|child| {
            let node = tree.node(child);
            let (candidate, _) = node.arrival.expect("children have an arrival move");
            MoveStats {
                candidate,
                visits: node.visits,
                mean_value: node.total_value / f64::from(node.visits.max(1)),
            }
        })
        .collect();
    SearchReport { moves }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Playout, UniformPolicy};

    const ITERATIONS: u32 = 200;

    /// Neutral values, all prior mass on one move.
    struct FavouriteMove(Move);

    impl Evaluator for FavouriteMove {
        fn evaluate(&mut self, _game: Game, moves: &[Move]) -> crate::Evaluation {
            let priors = moves
                .iter()
                .map(|&candidate| if candidate == self.0 { 1.0 } else { 0.0 })
                .collect();
            crate::Evaluation {
                value: crate::Value::for_first_player(0.5),
                priors,
            }
        }
    }

    fn puct_search(game: &Game, favourite: Move) -> SearchReport {
        let config = SearchConfig {
            iterations: ITERATIONS,
            exploration: 1.5,
            selection: Selection::Puct,
        };
        Mcts::new(config, FavouriteMove(favourite), 6).search(game)
    }

    #[test]
    fn puct_follows_a_strong_prior() {
        let game = Game::new(10);
        let favourite = game.legal_moves()[7];

        assert_eq!(puct_search(&game, favourite).best_move(), Some(favourite));
    }

    #[test]
    fn puct_root_visits_add_up_to_iterations() {
        let game = Game::new(11);
        let report = puct_search(&game, game.legal_moves()[3]);

        let visits: u32 = report.moves.iter().map(|stats| stats.visits).sum();
        assert_eq!(visits, ITERATIONS);
    }

    fn mcts(seed: u64) -> Mcts<Playout<UniformPolicy>> {
        let config = SearchConfig {
            iterations: ITERATIONS,
            ..SearchConfig::default()
        };
        Mcts::new(config, Playout::random(seed), seed)
    }

    #[test]
    fn best_move_is_legal() {
        let game = Game::new(5);

        let best = mcts(1).search(&game).best_move();

        assert!(game.legal_moves().contains(&best.expect("a move is found")));
    }

    #[test]
    fn root_visits_add_up_to_iterations() {
        let report = mcts(2).search(&Game::new(6));

        let visits: u32 = report.moves.iter().map(|stats| stats.visits).sum();
        assert_eq!(visits, ITERATIONS);
    }

    #[test]
    fn same_seed_gives_same_report() {
        let game = Game::new(7);

        assert_eq!(mcts(3).search(&game), mcts(3).search(&game));
    }

    #[test]
    fn finished_game_has_no_best_move() {
        let mut game = Game::new(8);
        while let Some(&chosen) = game.legal_moves().first() {
            game.play(chosen).expect("legal move");
        }

        assert_eq!(mcts(4).search(&game).best_move(), None);
    }

    #[test]
    fn best_move_is_the_most_visited() {
        let report = mcts(5).search(&Game::new(9));
        let most_visits = report.moves.iter().map(|stats| stats.visits).max();

        let best = report.best_move().expect("a move is found");

        let best_stats = report.moves.iter().find(|stats| stats.candidate == best);
        assert_eq!(best_stats.map(|stats| stats.visits), most_visits);
    }
}
