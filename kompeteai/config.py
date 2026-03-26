"""Configuration for KompeteAI."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class MCTSConfig:
    exploration_constant: float = 1.4  # UCB C parameter
    max_iterations: int = 100
    max_depth: int = 10
    top_k: int = 5  # Top-K for merging


@dataclass
class ScoringConfig:
    hidden_dim: int = 128
    num_features: int = 32
    threshold: float = 0.3  # Below this predicted score, prune


@dataclass
class RAGConfig:
    retrieval_count: int = 3
    similarity_threshold: float = 0.5


@dataclass
class DebugConfig:
    max_retries: int = 3
    failure_threshold: float = 0.3  # Activate when >30% of candidates fail


@dataclass
class PipelineConfig:
    max_time_seconds: int = 3600
    eval_timeout_seconds: int = 300
    token_budget: int = 200000
    temperature: float = 0.7


@dataclass
class KompeteAIConfig:
    mcts: MCTSConfig = field(default_factory=MCTSConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    rag: RAGConfig = field(default_factory=RAGConfig)
    debug: DebugConfig = field(default_factory=DebugConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
