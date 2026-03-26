"""KompeteAI: Accelerated Autonomous Multi-Agent System for ML Pipeline Generation.

Unofficial implementation of arXiv:2508.10177.
"""

from .config import KompeteAIConfig, MCTSConfig, ScoringConfig, RAGConfig
from .mcts import MCTS, MCTSNode, PipelineState
from .agents import CodeGenAgent, EvalAgent, RefinementAgent, IntegrationAgent, DebugAgent
from .scoring import PredictiveScorer, encode_pipeline, train_scorer
from .rag import KnowledgeBase, KnowledgeEntry, create_default_knowledge_base
from .pipeline import KompeteAIPipeline

__version__ = "0.1.0"
