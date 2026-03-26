"""Tests for end-to-end pipeline."""
import pytest
from kompeteai.pipeline import KompeteAIPipeline
from kompeteai.config import KompeteAIConfig, MCTSConfig


class TestPipeline:
    def test_solve(self):
        config = KompeteAIConfig(mcts=MCTSConfig(max_iterations=10, max_depth=3))
        pipeline = KompeteAIPipeline(config)
        result = pipeline.solve("Classify iris flowers into 3 species")
        assert result.model
        assert result.score is not None

    def test_history(self):
        config = KompeteAIConfig(mcts=MCTSConfig(max_iterations=5, max_depth=2))
        pipeline = KompeteAIPipeline(config)
        pipeline.solve("Predict house prices")
        history = pipeline.get_history()
        assert len(history) == 1
        assert "elapsed" in history[0]
        assert history[0]["nodes_explored"] > 0

    def test_multiple_problems(self):
        config = KompeteAIConfig(mcts=MCTSConfig(max_iterations=5, max_depth=2))
        pipeline = KompeteAIPipeline(config)
        r1 = pipeline.solve("Classify spam emails")
        r2 = pipeline.solve("Predict stock prices", domain="timeseries")
        assert len(pipeline.get_history()) == 2
