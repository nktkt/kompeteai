"""Monte Carlo Tree Search for ML pipeline exploration.

Implements the MCTS component:
- UCB1 selection: UCB(n) = win_value/visits + C * sqrt(ln(parent_visits)/visits)
- Expansion: generate pipeline variants via LLM
- Simulation: evaluate pipeline on validation data
- Backpropagation: update node statistics

Each node represents a pipeline configuration (preprocessing, features, model, hyperparams).
"""

import math
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple


@dataclass
class PipelineState:
    """A single ML pipeline configuration."""
    preprocessing: List[str] = field(default_factory=list)
    feature_engineering: List[str] = field(default_factory=list)
    model: str = ""
    hyperparams: Dict[str, float] = field(default_factory=dict)
    code: str = ""
    score: Optional[float] = None
    error: Optional[str] = None

    def describe(self) -> str:
        parts = []
        if self.preprocessing:
            parts.append(f"Preprocess: {', '.join(self.preprocessing)}")
        if self.feature_engineering:
            parts.append(f"Features: {', '.join(self.feature_engineering)}")
        if self.model:
            parts.append(f"Model: {self.model}")
        if self.hyperparams:
            parts.append(f"Params: {self.hyperparams}")
        return " | ".join(parts) if parts else "Empty pipeline"

    def to_dict(self) -> dict:
        return {
            "preprocessing": self.preprocessing,
            "feature_engineering": self.feature_engineering,
            "model": self.model, "hyperparams": self.hyperparams,
            "score": self.score, "error": self.error,
        }


@dataclass
class MCTSNode:
    """A node in the MCTS search tree."""
    state: PipelineState
    parent: Optional["MCTSNode"] = None
    children: List["MCTSNode"] = field(default_factory=list)
    visits: int = 0
    win_value: float = 0.0
    depth: int = 0

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0

    @property
    def avg_value(self) -> float:
        return self.win_value / max(self.visits, 1)

    def ucb(self, C: float = 1.4) -> float:
        """Upper Confidence Bound for tree selection."""
        if self.visits == 0:
            return float("inf")
        parent_visits = self.parent.visits if self.parent else 1
        exploitation = self.win_value / self.visits
        exploration = C * math.sqrt(math.log(max(parent_visits, 1)) / self.visits)
        return exploitation + exploration


class MCTS:
    """Monte Carlo Tree Search for ML pipeline optimization."""

    def __init__(
        self,
        expand_fn: Callable[[PipelineState], List[PipelineState]],
        evaluate_fn: Callable[[PipelineState], float],
        C: float = 1.4,
        max_depth: int = 10,
    ):
        """Initialize MCTS.

        Args:
            expand_fn: Generates child pipeline states from a parent state.
            evaluate_fn: Evaluates a pipeline state, returns score in [0, 1].
            C: UCB exploration constant.
            max_depth: Maximum tree depth.
        """
        self.expand_fn = expand_fn
        self.evaluate_fn = evaluate_fn
        self.C = C
        self.max_depth = max_depth
        self.root: Optional[MCTSNode] = None

    def search(self, initial_state: PipelineState, iterations: int = 100) -> MCTSNode:
        """Run MCTS search.

        Args:
            initial_state: Root pipeline configuration.
            iterations: Number of MCTS iterations.

        Returns:
            Root node with fully explored tree.
        """
        self.root = MCTSNode(state=initial_state, depth=0)

        for _ in range(iterations):
            # Selection
            node = self._select(self.root)

            # Expansion
            if node.visits > 0 and node.depth < self.max_depth:
                node = self._expand(node)

            # Simulation
            score = self._simulate(node)

            # Backpropagation
            self._backpropagate(node, score)

        return self.root

    def _select(self, node: MCTSNode) -> MCTSNode:
        """Select a leaf node using UCB1."""
        while not node.is_leaf:
            node = max(node.children, key=lambda c: c.ucb(self.C))
        return node

    def _expand(self, node: MCTSNode) -> MCTSNode:
        """Expand a node by generating child pipeline variants."""
        child_states = self.expand_fn(node.state)
        for state in child_states:
            child = MCTSNode(state=state, parent=node, depth=node.depth + 1)
            node.children.append(child)
        # Return a random child for simulation
        if node.children:
            return random.choice(node.children)
        return node

    def _simulate(self, node: MCTSNode) -> float:
        """Evaluate the pipeline at this node."""
        score = self.evaluate_fn(node.state)
        node.state.score = score
        return score

    def _backpropagate(self, node: MCTSNode, score: float):
        """Propagate the result up the tree."""
        while node is not None:
            node.visits += 1
            node.win_value += score
            node = node.parent

    def get_top_k(self, k: int = 5) -> List[MCTSNode]:
        """Get the top-K nodes by average value."""
        all_nodes = self._collect_all_nodes(self.root)
        scored = [n for n in all_nodes if n.state.score is not None]
        scored.sort(key=lambda n: n.state.score or 0, reverse=True)
        return scored[:k]

    def _collect_all_nodes(self, node: Optional[MCTSNode]) -> List[MCTSNode]:
        if node is None:
            return []
        result = [node]
        for child in node.children:
            result.extend(self._collect_all_nodes(child))
        return result

    def get_stats(self) -> dict:
        all_nodes = self._collect_all_nodes(self.root)
        scored = [n for n in all_nodes if n.state.score is not None]
        scores = [n.state.score for n in scored]
        return {
            "total_nodes": len(all_nodes),
            "evaluated_nodes": len(scored),
            "max_depth": max((n.depth for n in all_nodes), default=0),
            "best_score": max(scores) if scores else 0,
            "avg_score": sum(scores) / len(scores) if scores else 0,
        }
