"""End-to-end KompeteAI pipeline orchestrator.

Full flow: Problem -> RAG Context -> MCTS Search -> Scoring Filter ->
Debug Failures -> Merge Top-K -> Final Solution
"""

import time
from typing import Callable, Dict, List, Optional

from .config import KompeteAIConfig
from .mcts import MCTS, MCTSNode, PipelineState
from .agents import CodeGenAgent, EvalAgent, RefinementAgent, IntegrationAgent, DebugAgent
from .scoring import PredictiveScorer, train_scorer
from .rag import KnowledgeBase, create_default_knowledge_base


class KompeteAIPipeline:
    """Complete KompeteAI system."""

    def __init__(
        self,
        config: Optional[KompeteAIConfig] = None,
        llm_fn: Optional[Callable] = None,
        eval_fn: Optional[Callable] = None,
    ):
        self.config = config or KompeteAIConfig()
        self.code_gen = CodeGenAgent(llm_fn)
        self.evaluator = EvalAgent(eval_fn)
        self.refiner = RefinementAgent(llm_fn)
        self.integrator = IntegrationAgent(llm_fn)
        self.debugger = DebugAgent(llm_fn)
        self.scorer = PredictiveScorer()
        self.kb = create_default_knowledge_base()
        self._history: List[dict] = []

    def solve(self, problem: str, domain: str = "tabular") -> PipelineState:
        """Solve an ML problem end-to-end.

        Args:
            problem: Problem description.
            domain: Data domain ("tabular", "text", "timeseries").

        Returns:
            Final merged pipeline solution.
        """
        t0 = time.time()

        # 1. RAG: retrieve relevant knowledge
        context_entries = self.kb.retrieve(problem, domain, self.config.rag.retrieval_count)
        context = "\n".join(e.description for e in context_entries)

        # 2. Generate initial pipeline
        initial = self.code_gen.generate(problem, context)

        # 3. MCTS Search
        def expand_fn(state: PipelineState) -> List[PipelineState]:
            return self.code_gen.generate_variants(state, n=3)

        def evaluate_fn(state: PipelineState) -> float:
            # Use predictive scorer for pruning
            predicted = self.scorer.predict(state)
            if predicted < self.config.scoring.threshold:
                state.score = predicted
                return predicted
            # Full evaluation for promising candidates
            return self.evaluator.evaluate(state)

        mcts = MCTS(expand_fn, evaluate_fn,
                     C=self.config.mcts.exploration_constant,
                     max_depth=self.config.mcts.max_depth)
        root = mcts.search(initial, self.config.mcts.max_iterations)

        # 4. Debug failed pipelines
        all_nodes = mcts._collect_all_nodes(root)
        failed = [n for n in all_nodes if n.state.error]
        failure_rate = len(failed) / max(len(all_nodes), 1)
        if self.debugger.should_activate(failure_rate, self.config.debug.failure_threshold):
            for node in failed[:self.config.debug.max_retries]:
                fixed = self.debugger.debug(node.state)
                score = self.evaluator.evaluate(fixed)
                fixed.score = score

        # 5. Train scorer on collected data
        evaluated = [n.state for n in all_nodes if n.state.score is not None]
        scores = [s.score for s in evaluated]
        if evaluated and scores:
            train_scorer(self.scorer, evaluated, scores, epochs=20)

        # 6. Get top-K and merge
        top_k = mcts.get_top_k(self.config.mcts.top_k)
        top_states = [n.state for n in top_k]

        if len(top_states) >= 2:
            final = self.integrator.merge(top_states, strategy="stacking")
            # Evaluate the merged solution
            final.score = self.evaluator.evaluate(final)
        elif top_states:
            final = top_states[0]
        else:
            final = initial

        elapsed = time.time() - t0
        stats = mcts.get_stats()
        self._history.append({
            "problem": problem, "elapsed": elapsed,
            "nodes_explored": stats["total_nodes"],
            "best_score": stats["best_score"],
            "final_score": final.score,
        })

        return final

    def get_history(self) -> List[dict]:
        return self._history
