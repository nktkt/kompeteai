"""Specialized agents for the KompeteAI pipeline.

Agents:
- CodeGenAgent: generates ML pipeline code
- EvalAgent: evaluates pipeline performance
- RefinementAgent: improves underperforming solutions
- IntegrationAgent: merges top-K candidates
- DebugAgent: identifies and corrects errors with accelerated debugging
"""

from typing import Callable, Dict, List, Optional

from .mcts import PipelineState


class BaseAgent:
    """Base class for all KompeteAI agents."""

    def __init__(self, name: str, llm_fn: Optional[Callable] = None):
        self.name = name
        self._llm_fn = llm_fn

    def _call_llm(self, prompt: str) -> str:
        if self._llm_fn:
            return self._llm_fn(prompt)
        return ""


class CodeGenAgent(BaseAgent):
    """Generates ML pipeline code from a problem description."""

    def __init__(self, llm_fn: Optional[Callable] = None):
        super().__init__("code_gen", llm_fn)

    def generate(self, problem: str, context: str = "") -> PipelineState:
        prompt = (
            f"Generate a complete ML pipeline for:\n{problem}\n"
            f"Context:\n{context}\n"
            f"Output: preprocessing steps, feature engineering, model, hyperparameters, and Python code."
        )
        response = self._call_llm(prompt)
        return self._parse_response(response, problem)

    def generate_variants(self, state: PipelineState, n: int = 3) -> List[PipelineState]:
        """Generate N variant pipelines from an existing state."""
        prompt = (
            f"Given this ML pipeline:\n{state.describe()}\n"
            f"Generate {n} improved variants with different approaches."
        )
        response = self._call_llm(prompt)
        return self._parse_variants(response, state, n)

    def _parse_response(self, response: str, problem: str) -> PipelineState:
        # In production: parse LLM JSON output
        # Here: return a structured default
        return PipelineState(
            preprocessing=["StandardScaler", "SimpleImputer"],
            feature_engineering=["PolynomialFeatures"],
            model="RandomForest",
            hyperparams={"n_estimators": 100, "max_depth": 10},
            code=response or f"# Pipeline for: {problem}",
        )

    def _parse_variants(self, response: str, base: PipelineState, n: int) -> List[PipelineState]:
        models = ["RandomForest", "XGBoost", "LightGBM", "CatBoost", "LogisticRegression"]
        preprocessing_options = [
            ["StandardScaler"], ["MinMaxScaler"], ["RobustScaler"],
            ["StandardScaler", "PCA"], ["QuantileTransformer"],
        ]
        variants = []
        for i in range(min(n, len(models))):
            variants.append(PipelineState(
                preprocessing=preprocessing_options[i % len(preprocessing_options)],
                feature_engineering=base.feature_engineering.copy(),
                model=models[i % len(models)],
                hyperparams={"n_estimators": 100 + i * 50, "max_depth": 5 + i * 2},
                code=f"# Variant {i+1}: {models[i % len(models)]}",
            ))
        return variants


class EvalAgent(BaseAgent):
    """Evaluates ML pipelines on validation data."""

    def __init__(self, eval_fn: Optional[Callable] = None):
        super().__init__("eval")
        self._eval_fn = eval_fn

    def evaluate(self, state: PipelineState) -> float:
        """Evaluate a pipeline and return score in [0, 1]."""
        if self._eval_fn:
            return self._eval_fn(state)
        # Mock evaluation based on pipeline complexity
        score = 0.5
        if state.model in ("XGBoost", "LightGBM", "CatBoost"):
            score += 0.1
        if "PCA" in state.preprocessing or "PolynomialFeatures" in state.feature_engineering:
            score += 0.05
        n_est = state.hyperparams.get("n_estimators", 100)
        score += min(n_est / 1000, 0.1)
        return min(max(score + (hash(state.model) % 100) / 1000, 0.0), 1.0)


class RefinementAgent(BaseAgent):
    """Refines underperforming pipelines."""

    def __init__(self, llm_fn: Optional[Callable] = None):
        super().__init__("refinement", llm_fn)

    def refine(self, state: PipelineState) -> PipelineState:
        """Improve a pipeline based on its current performance."""
        refined = PipelineState(
            preprocessing=state.preprocessing.copy(),
            feature_engineering=state.feature_engineering + ["feature_selection"],
            model=state.model,
            hyperparams={**state.hyperparams, "n_estimators": state.hyperparams.get("n_estimators", 100) + 50},
            code=state.code + "\n# Refined: added feature selection, increased estimators",
        )
        return refined


class IntegrationAgent(BaseAgent):
    """Merges top-K pipeline candidates into an ensemble or stacked solution."""

    def __init__(self, llm_fn: Optional[Callable] = None):
        super().__init__("integration", llm_fn)

    def merge(self, candidates: List[PipelineState], strategy: str = "stacking") -> PipelineState:
        """Merge top candidates into a single solution.

        Strategies: "stacking", "voting", "cherry_pick"
        """
        if not candidates:
            return PipelineState()

        if strategy == "voting":
            return self._voting_merge(candidates)
        elif strategy == "stacking":
            return self._stacking_merge(candidates)
        else:
            return self._cherry_pick(candidates)

    def _voting_merge(self, candidates: List[PipelineState]) -> PipelineState:
        models = [c.model for c in candidates if c.model]
        code = f"# VotingEnsemble of: {', '.join(models)}"
        return PipelineState(
            preprocessing=candidates[0].preprocessing.copy(),
            feature_engineering=candidates[0].feature_engineering.copy(),
            model=f"VotingEnsemble({', '.join(models)})",
            hyperparams={"n_models": len(models)},
            code=code,
        )

    def _stacking_merge(self, candidates: List[PipelineState]) -> PipelineState:
        models = [c.model for c in candidates if c.model]
        code = f"# StackingEnsemble: base=[{', '.join(models)}], meta=LogisticRegression"
        return PipelineState(
            preprocessing=candidates[0].preprocessing.copy(),
            feature_engineering=list(set(
                fe for c in candidates for fe in c.feature_engineering
            )),
            model=f"Stacking(base=[{', '.join(models)}], meta=LR)",
            hyperparams={"n_base_models": len(models)},
            code=code,
        )

    def _cherry_pick(self, candidates: List[PipelineState]) -> PipelineState:
        best = max(candidates, key=lambda c: c.score or 0)
        all_features = list(set(
            fe for c in candidates for fe in c.feature_engineering
        ))
        return PipelineState(
            preprocessing=best.preprocessing.copy(),
            feature_engineering=all_features,
            model=best.model,
            hyperparams=best.hyperparams.copy(),
            code=f"# Cherry-picked from {len(candidates)} candidates; best model: {best.model}",
        )


class DebugAgent(BaseAgent):
    """Accelerated debugging: identifies errors and generates fixes."""

    def __init__(self, llm_fn: Optional[Callable] = None):
        super().__init__("debug", llm_fn)

    def debug(self, state: PipelineState) -> PipelineState:
        """Attempt to fix a failed pipeline.

        Returns a corrected PipelineState with the error resolved.
        """
        if not state.error:
            return state

        fixed = PipelineState(
            preprocessing=state.preprocessing.copy(),
            feature_engineering=state.feature_engineering.copy(),
            model=state.model,
            hyperparams=state.hyperparams.copy(),
            code=state.code + f"\n# Debug fix for: {state.error}",
            error=None,
        )

        # Common fixes
        if "NaN" in (state.error or ""):
            fixed.preprocessing = ["SimpleImputer"] + fixed.preprocessing
        elif "memory" in (state.error or "").lower():
            fixed.hyperparams["n_estimators"] = min(
                fixed.hyperparams.get("n_estimators", 100), 50
            )
        elif "convergence" in (state.error or "").lower():
            fixed.hyperparams["max_iter"] = 1000

        return fixed

    def should_activate(self, failure_rate: float, threshold: float = 0.3) -> bool:
        """Check if debugging should be activated based on failure rate."""
        return failure_rate > threshold
