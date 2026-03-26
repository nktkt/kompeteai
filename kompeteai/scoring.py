"""Predictive scoring model for early pipeline evaluation.

Predicts pipeline performance WITHOUT full execution, enabling
rapid candidate elimination. The paper reports 6.9x speedup.

Input features: pipeline structure, algorithm type, hyperparams, complexity.
Output: estimated validation metric [0, 1].
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional

from .mcts import PipelineState
from .config import ScoringConfig


MODEL_ENCODING = {
    "RandomForest": 0, "XGBoost": 1, "LightGBM": 2, "CatBoost": 3,
    "LogisticRegression": 4, "SVM": 5, "KNN": 6, "MLP": 7,
}

PREPROCESSING_ENCODING = {
    "StandardScaler": 0, "MinMaxScaler": 1, "RobustScaler": 2,
    "PCA": 3, "SimpleImputer": 4, "QuantileTransformer": 5,
    "PolynomialFeatures": 6, "feature_selection": 7,
}


def encode_pipeline(state: PipelineState, num_features: int = 32) -> torch.Tensor:
    """Encode a pipeline state into a fixed-size feature vector."""
    features = torch.zeros(num_features)

    # Model type (one-hot-ish)
    base_model = state.model.split("(")[0] if state.model else ""
    if base_model in MODEL_ENCODING:
        features[MODEL_ENCODING[base_model]] = 1.0

    # Preprocessing flags
    for step in state.preprocessing:
        if step in PREPROCESSING_ENCODING:
            features[8 + PREPROCESSING_ENCODING[step]] = 1.0

    # Feature engineering flags
    for fe in state.feature_engineering:
        if fe in PREPROCESSING_ENCODING:
            features[16 + PREPROCESSING_ENCODING[fe]] = 1.0

    # Hyperparameter features (normalized)
    features[24] = min(state.hyperparams.get("n_estimators", 100) / 500, 1.0)
    features[25] = min(state.hyperparams.get("max_depth", 10) / 30, 1.0)
    features[26] = min(state.hyperparams.get("learning_rate", 0.1), 1.0)

    # Complexity features
    features[27] = len(state.preprocessing) / 5
    features[28] = len(state.feature_engineering) / 5
    features[29] = len(state.hyperparams) / 10

    return features


class PredictiveScorer(nn.Module):
    """Neural model predicting pipeline performance."""

    def __init__(self, config: Optional[ScoringConfig] = None):
        super().__init__()
        cfg = config or ScoringConfig()
        self.net = nn.Sequential(
            nn.Linear(cfg.num_features, cfg.hidden_dim),
            nn.ReLU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.Linear(cfg.hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    def predict(self, state: PipelineState) -> float:
        """Predict score for a single pipeline."""
        self.eval()
        with torch.no_grad():
            features = encode_pipeline(state).unsqueeze(0)
            return self.forward(features).item()

    def predict_batch(self, states: List[PipelineState]) -> List[float]:
        """Predict scores for a batch of pipelines."""
        self.eval()
        with torch.no_grad():
            features = torch.stack([encode_pipeline(s) for s in states])
            return self.forward(features).tolist()

    def should_prune(self, state: PipelineState, threshold: float = 0.3) -> bool:
        """Return True if the pipeline is predicted to score below threshold."""
        return self.predict(state) < threshold


def train_scorer(
    scorer: PredictiveScorer,
    states: List[PipelineState],
    scores: List[float],
    epochs: int = 50,
    lr: float = 1e-3,
) -> List[float]:
    """Train the scoring model on historical pipeline evaluations."""
    features = torch.stack([encode_pipeline(s) for s in states])
    targets = torch.tensor(scores, dtype=torch.float32)

    optimizer = torch.optim.Adam(scorer.parameters(), lr=lr)
    losses = []

    scorer.train()
    for epoch in range(epochs):
        pred = scorer(features)
        loss = F.mse_loss(pred, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    return losses
