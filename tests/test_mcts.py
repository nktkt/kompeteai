"""Tests for MCTS."""
import pytest
from kompeteai.mcts import MCTS, MCTSNode, PipelineState


def dummy_expand(state):
    return [
        PipelineState(model="RF", hyperparams={"n": 100}),
        PipelineState(model="XGB", hyperparams={"n": 200}),
    ]

def dummy_eval(state):
    scores = {"RF": 0.7, "XGB": 0.85, "LGB": 0.8}
    return scores.get(state.model, 0.5)


class TestMCTSNode:
    def test_ucb_unvisited(self):
        node = MCTSNode(state=PipelineState())
        assert node.ucb() == float("inf")

    def test_ucb_visited(self):
        parent = MCTSNode(state=PipelineState(), visits=10)
        child = MCTSNode(state=PipelineState(), parent=parent, visits=5, win_value=3.0)
        assert child.ucb(1.4) > 0

    def test_is_leaf(self):
        node = MCTSNode(state=PipelineState())
        assert node.is_leaf

    def test_avg_value(self):
        node = MCTSNode(state=PipelineState(), visits=4, win_value=2.0)
        assert node.avg_value == 0.5


class TestMCTS:
    def test_search(self):
        mcts = MCTS(dummy_expand, dummy_eval, max_depth=3)
        root = mcts.search(PipelineState(model="RF"), iterations=20)
        assert root.visits == 20

    def test_top_k(self):
        mcts = MCTS(dummy_expand, dummy_eval, max_depth=3)
        mcts.search(PipelineState(model="RF"), iterations=20)
        top = mcts.get_top_k(3)
        assert len(top) <= 3
        if len(top) >= 2:
            assert top[0].state.score >= top[1].state.score

    def test_stats(self):
        mcts = MCTS(dummy_expand, dummy_eval, max_depth=3)
        mcts.search(PipelineState(model="RF"), iterations=10)
        stats = mcts.get_stats()
        assert stats["total_nodes"] > 1
        assert stats["best_score"] > 0

    def test_backpropagation(self):
        mcts = MCTS(dummy_expand, dummy_eval)
        root = mcts.search(PipelineState(), iterations=5)
        assert root.win_value > 0
