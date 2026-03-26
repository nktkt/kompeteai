"""Tests for predictive scoring model."""
import pytest
import torch
from kompeteai.scoring import PredictiveScorer, encode_pipeline, train_scorer
from kompeteai.mcts import PipelineState


class TestEncoding:
    def test_shape(self):
        state = PipelineState(model="XGBoost", preprocessing=["StandardScaler"])
        vec = encode_pipeline(state)
        assert vec.shape == (32,)

    def test_different_models_different(self):
        v1 = encode_pipeline(PipelineState(model="XGBoost"))
        v2 = encode_pipeline(PipelineState(model="RandomForest"))
        assert not torch.equal(v1, v2)


class TestScorer:
    def test_predict(self):
        scorer = PredictiveScorer()
        state = PipelineState(model="XGBoost")
        score = scorer.predict(state)
        assert 0 <= score <= 1

    def test_batch(self):
        scorer = PredictiveScorer()
        states = [PipelineState(model="RF"), PipelineState(model="XGB")]
        scores = scorer.predict_batch(states)
        assert len(scores) == 2

    def test_train(self):
        scorer = PredictiveScorer()
        states = [PipelineState(model="RF"), PipelineState(model="XGB"),
                  PipelineState(model="LightGBM"), PipelineState(model="CatBoost")]
        scores = [0.7, 0.85, 0.82, 0.83]
        losses = train_scorer(scorer, states, scores, epochs=20)
        assert losses[-1] < losses[0]

    def test_prune(self):
        scorer = PredictiveScorer()
        state = PipelineState(model="XGBoost")
        # Should return bool
        result = scorer.should_prune(state, threshold=0.99)
        assert isinstance(result, bool)
