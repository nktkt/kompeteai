"""Retrieval-Augmented Generation for domain knowledge injection.

Retrieves relevant strategies from a knowledge base of:
- Kaggle notebook patterns
- arXiv paper techniques
- Historical pipeline successes

Queries use problem characteristics (data type, target, features).
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class KnowledgeEntry:
    """A single entry in the RAG knowledge base."""
    id: str
    title: str
    source: str  # "kaggle", "arxiv", "historical"
    domain: str  # "tabular", "text", "timeseries", "image"
    technique: str
    description: str
    code_snippet: str = ""
    tags: List[str] = field(default_factory=list)
    score: float = 0.0  # Relevance score when retrieved


class KnowledgeBase:
    """In-memory knowledge base for RAG retrieval."""

    def __init__(self):
        self.entries: List[KnowledgeEntry] = []

    def add(self, entry: KnowledgeEntry):
        self.entries.append(entry)

    def add_batch(self, entries: List[KnowledgeEntry]):
        self.entries.extend(entries)

    def retrieve(
        self, query: str, domain: str = "", top_k: int = 3,
    ) -> List[KnowledgeEntry]:
        """Retrieve most relevant entries for a query.

        Uses simple keyword matching. In production, use embeddings.
        """
        scored = []
        query_tokens = set(query.lower().split())

        for entry in self.entries:
            score = 0.0
            entry_tokens = set(
                entry.title.lower().split() +
                entry.description.lower().split() +
                [t.lower() for t in entry.tags]
            )
            overlap = query_tokens & entry_tokens
            score = len(overlap) / max(len(query_tokens), 1)

            if domain and entry.domain == domain:
                score += 0.3

            if score > 0:
                entry_copy = KnowledgeEntry(
                    id=entry.id, title=entry.title, source=entry.source,
                    domain=entry.domain, technique=entry.technique,
                    description=entry.description, code_snippet=entry.code_snippet,
                    tags=entry.tags, score=score,
                )
                scored.append(entry_copy)

        scored.sort(key=lambda e: e.score, reverse=True)
        return scored[:top_k]

    def __len__(self) -> int:
        return len(self.entries)


def create_default_knowledge_base() -> KnowledgeBase:
    """Create a knowledge base with common ML patterns."""
    kb = KnowledgeBase()
    kb.add_batch([
        KnowledgeEntry(
            "kb001", "Target Encoding for Categorical Features", "kaggle",
            "tabular", "feature_engineering",
            "Replace categorical values with target mean. Reduces dimensionality "
            "and captures target correlation. Use with cross-validation to avoid leakage.",
            tags=["categorical", "encoding", "target", "tabular"],
        ),
        KnowledgeEntry(
            "kb002", "XGBoost with Bayesian Hyperparameter Tuning", "kaggle",
            "tabular", "model_selection",
            "XGBoost with Optuna-based Bayesian optimization consistently wins tabular competitions. "
            "Key hyperparams: learning_rate, max_depth, n_estimators, subsample, colsample_bytree.",
            tags=["xgboost", "hyperparameter", "tuning", "bayesian", "tabular"],
        ),
        KnowledgeEntry(
            "kb003", "Stacking Ensemble for Tabular Data", "kaggle",
            "tabular", "ensemble",
            "Two-level stacking: base models (RF, XGB, LGB, CatBoost) with "
            "logistic regression meta-learner. Use out-of-fold predictions to avoid overfitting.",
            tags=["stacking", "ensemble", "tabular", "meta-learner"],
        ),
        KnowledgeEntry(
            "kb004", "Feature Interaction via PolynomialFeatures", "arxiv",
            "tabular", "feature_engineering",
            "Polynomial feature interactions capture non-linear relationships. "
            "Degree 2 is usually sufficient; higher degrees cause feature explosion.",
            tags=["polynomial", "interaction", "features", "tabular"],
        ),
        KnowledgeEntry(
            "kb005", "Handling Missing Values with IterativeImputer", "arxiv",
            "tabular", "preprocessing",
            "IterativeImputer (MICE) models each feature with missing values as a "
            "function of other features. Superior to simple mean/median imputation.",
            tags=["missing", "imputation", "preprocessing", "tabular"],
        ),
        KnowledgeEntry(
            "kb006", "Time Series Feature Engineering", "kaggle",
            "timeseries", "feature_engineering",
            "Lag features, rolling statistics, date decomposition (day, month, weekday), "
            "and Fourier features for seasonality capture.",
            tags=["timeseries", "lag", "rolling", "seasonal", "features"],
        ),
        KnowledgeEntry(
            "kb007", "TF-IDF + LightGBM for Text Classification", "kaggle",
            "text", "model_selection",
            "TF-IDF vectorization with LightGBM classifier is a strong baseline "
            "for text classification tasks, often competitive with transformers.",
            tags=["text", "tfidf", "lightgbm", "classification", "nlp"],
        ),
    ])
    return kb
