use azul_engine::{Game, Move};
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::{Rng, SeedableRng};

use crate::tree::{NodeId, Tree};
use crate::{Evaluator, Value};

/// Tunable search parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SearchConfig {
    /// Number of simulations per move.
    pub iterations: u32,
    /// UCT exploration constant.
    pub exploration: f64,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            iterations: 1_000,
            exploration: std::f64::consts::SQRT_2,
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
        let mut tree = Tree::new(game.legal_moves());
        if tree.node(Tree::ROOT).edges.is_empty() {
            return SearchReport::default();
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
        backpropagate(tree, leaf, evaluation.value);
    }

    /// Selection by UCT, then expansion of one untried move.
    fn descend(&self, tree: &mut Tree, game: &mut Game) -> NodeId {
        let round = game.round();
        let mut node = Tree::ROOT;
        loop {
            // Unplayed moves are tried last to first.
            let unplayed = tree
                .node(node)
                .edges
                .iter()
                .rposition(|edge| edge.child.is_none());
            if let Some(edge_index) = unplayed {
                return expand(tree, node, edge_index, game, round);
            }
            let Some(child) = self.select_child(tree, node) else {
                return node;
            };
            let (chosen, _) = tree
                .node(child)
                .arrival
                .expect("children have an arrival move");
            game.play(chosen)
                .expect("tree moves stay legal within a round");
            node = child;
        }
    }

    fn select_child(&self, tree: &Tree, parent: NodeId) -> Option<NodeId> {
        let parent_node = tree.node(parent);
        let log_parent_visits = f64::from(parent_node.visits.max(1)).ln();
        let upper_bound = |child: NodeId| {
            let child_node = tree.node(child);
            let visits = f64::from(child_node.visits.max(1));
            child_node.total_value / visits
                + self.config.exploration * (log_parent_visits / visits).sqrt()
        };
        // Tried order, as `max_by` keeps the last of equal scores.
        parent_node
            .edges
            .iter()
            .rev()
            .filter_map(|edge| edge.child)
            .max_by(|left, right| upper_bound(*left).total_cmp(&upper_bound(*right)))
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
