use azul_engine::{Move, PlayerId};

/// Index of a node in the [`Tree`] arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct NodeId(usize);

/// A move available from a node, its prior and, once played, its child.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Edge {
    pub(crate) candidate: Move,
    pub(crate) prior: f32,
    pub(crate) child: Option<NodeId>,
}

/// Search statistics of one position reached by one move.
#[derive(Debug, Clone)]
pub(crate) struct Node {
    pub(crate) parent: Option<NodeId>,
    /// Move that led here and the player who made it (`None` at the root).
    pub(crate) arrival: Option<(Move, PlayerId)>,
    /// Moves inside the current round; empty once the round or game ends.
    pub(crate) edges: Vec<Edge>,
    pub(crate) visits: u32,
    /// Sum of values from the point of view of the player who made `arrival`.
    pub(crate) total_value: f64,
}

/// Nodes stored in a flat arena; nodes refer to each other by index.
#[derive(Debug, Clone, Default)]
pub(crate) struct Tree {
    nodes: Vec<Node>,
}

impl Tree {
    pub(crate) const ROOT: NodeId = NodeId(0);

    /// Tree holding only a root with the given moves.
    pub(crate) fn new(root_moves: Vec<Move>) -> Self {
        let root = Node {
            parent: None,
            arrival: None,
            edges: unplayed_edges(root_moves),
            visits: 0,
            total_value: 0.0,
        };
        Self { nodes: vec![root] }
    }

    pub(crate) fn node(&self, id: NodeId) -> &Node {
        &self.nodes[id.0]
    }

    pub(crate) fn node_mut(&mut self, id: NodeId) -> &mut Node {
        &mut self.nodes[id.0]
    }

    /// Replaces the priors of `id`'s edges; ignored unless there is one per edge.
    pub(crate) fn set_priors(&mut self, id: NodeId, priors: &[f32]) {
        let edges = &mut self.node_mut(id).edges;
        if priors.len() != edges.len() {
            return;
        }
        for (edge, &prior) in edges.iter_mut().zip(priors) {
            edge.prior = prior;
        }
    }

    /// Creates the child behind `parent`'s edge `edge_index`, played by `mover`.
    pub(crate) fn add_child(
        &mut self,
        parent: NodeId,
        edge_index: usize,
        mover: PlayerId,
        child_moves: Vec<Move>,
    ) -> NodeId {
        let id = NodeId(self.nodes.len());
        let edge = &mut self.node_mut(parent).edges[edge_index];
        edge.child = Some(id);
        let candidate = edge.candidate;
        self.nodes.push(Node {
            parent: Some(parent),
            arrival: Some((candidate, mover)),
            edges: unplayed_edges(child_moves),
            visits: 0,
            total_value: 0.0,
        });
        id
    }
}

/// Edges with a uniform prior until an evaluator provides one.
fn unplayed_edges(moves: Vec<Move>) -> Vec<Edge> {
    let prior = 1.0 / moves.len().max(1) as f32;
    moves
        .into_iter()
        .map(|candidate| Edge {
            candidate,
            prior,
            child: None,
        })
        .collect()
}
