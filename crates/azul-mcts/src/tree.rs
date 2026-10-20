use azul_engine::{Move, PlayerId};

/// Index of a node in the [`Tree`] arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct NodeId(usize);

/// Search statistics of one position reached by one move.
#[derive(Debug, Clone)]
pub(crate) struct Node {
    pub(crate) parent: Option<NodeId>,
    /// Move that led here and the player who made it (`None` at the root).
    pub(crate) arrival: Option<(Move, PlayerId)>,
    pub(crate) children: Vec<NodeId>,
    pub(crate) untried_moves: Vec<Move>,
    pub(crate) visits: u32,
    /// Sum of values from the point of view of the player who made `arrival`.
    pub(crate) total_value: f64,
}

/// Nodes stored in a flat arena; children refer to each other by index.
#[derive(Debug, Clone, Default)]
pub(crate) struct Tree {
    nodes: Vec<Node>,
}

impl Tree {
    pub(crate) const ROOT: NodeId = NodeId(0);

    /// Tree holding only a root with the given moves to try.
    pub(crate) fn new(root_moves: Vec<Move>) -> Self {
        let root = Node {
            parent: None,
            arrival: None,
            children: Vec::new(),
            untried_moves: root_moves,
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

    /// Adds a child of `parent` reached by `arrival`, with its own moves to try.
    pub(crate) fn add_child(
        &mut self,
        parent: NodeId,
        arrival: (Move, PlayerId),
        untried_moves: Vec<Move>,
    ) -> NodeId {
        let id = NodeId(self.nodes.len());
        self.nodes.push(Node {
            parent: Some(parent),
            arrival: Some(arrival),
            children: Vec::new(),
            untried_moves,
            visits: 0,
            total_value: 0.0,
        });
        self.node_mut(parent).children.push(id);
        id
    }
}
