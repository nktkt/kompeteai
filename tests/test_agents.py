"""Tests for agents."""
import pytest
from kompeteai.agents import *
from kompeteai.mcts import PipelineState


class TestCodeGenAgent:
    def test_generate(self):
        agent = CodeGenAgent()
        state = agent.generate("Classify iris flowers")
        assert state.model
        assert state.preprocessing

    def test_variants(self):
        agent = CodeGenAgent()
        base = PipelineState(model="RF", feature_engineering=["PCA"])
        variants = agent.generate_variants(base, n=3)
        assert len(variants) == 3
        models = [v.model for v in variants]
        assert len(set(models)) > 1


class TestEvalAgent:
    def test_evaluate(self):
        agent = EvalAgent()
        state = PipelineState(model="XGBoost")
        score = agent.evaluate(state)
        assert 0 <= score <= 1

    def test_custom_eval(self):
        agent = EvalAgent(eval_fn=lambda s: 0.99)
        assert agent.evaluate(PipelineState()) == 0.99


class TestRefinementAgent:
    def test_refine(self):
        agent = RefinementAgent()
        state = PipelineState(model="RF", hyperparams={"n_estimators": 100})
        refined = agent.refine(state)
        assert refined.hyperparams["n_estimators"] > 100
        assert "feature_selection" in refined.feature_engineering


class TestIntegrationAgent:
    def test_voting(self):
        agent = IntegrationAgent()
        candidates = [PipelineState(model="RF", score=0.8), PipelineState(model="XGB", score=0.85)]
        merged = agent.merge(candidates, strategy="voting")
        assert "VotingEnsemble" in merged.model

    def test_stacking(self):
        agent = IntegrationAgent()
        candidates = [PipelineState(model="RF"), PipelineState(model="LGB")]
        merged = agent.merge(candidates, strategy="stacking")
        assert "Stacking" in merged.model

    def test_cherry_pick(self):
        agent = IntegrationAgent()
        candidates = [
            PipelineState(model="RF", score=0.7, feature_engineering=["PCA"]),
            PipelineState(model="XGB", score=0.9, feature_engineering=["poly"]),
        ]
        merged = agent.merge(candidates, strategy="cherry_pick")
        assert merged.model == "XGB"

    def test_empty(self):
        agent = IntegrationAgent()
        merged = agent.merge([])
        assert merged.model == ""


class TestDebugAgent:
    def test_fix_nan(self):
        agent = DebugAgent()
        state = PipelineState(model="RF", error="ValueError: NaN in input")
        fixed = agent.debug(state)
        assert fixed.error is None
        assert "SimpleImputer" in fixed.preprocessing

    def test_no_error(self):
        agent = DebugAgent()
        state = PipelineState(model="RF")
        assert agent.debug(state).model == "RF"

    def test_should_activate(self):
        agent = DebugAgent()
        assert agent.should_activate(0.5)
        assert not agent.should_activate(0.1)
