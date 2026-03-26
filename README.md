# KompeteAI: Accelerated Autonomous Multi-Agent System for ML Pipeline Generation

**Unofficial** implementation of [KompeteAI](https://arxiv.org/abs/2508.10177) (arXiv:2508.10177) by Kulibaba et al. (2025).

## What This Implements

KompeteAI is an AutoML framework that uses MCTS-based search with specialized agents to automatically generate ML pipelines. It outperforms RD-Agent, AIDE, and ML-Master by ~3% on MLE-Bench.

| Component | Description | Status |
|-----------|-------------|--------|
| MCTS search | UCB1 selection, expansion, simulation, backpropagation | Implemented |
| CodeGen agent | Generates ML pipeline variants | Implemented |
| Eval agent | Evaluates pipelines on validation data | Implemented |
| Refinement agent | Improves underperforming solutions | Implemented |
| Integration agent | Merges top-K via stacking/voting/cherry-pick | Implemented |
| Debug agent | Accelerated debugging for failed pipelines | Implemented |
| Predictive scorer | Neural model for early pipeline evaluation (6.9x speedup) | Implemented |
| RAG knowledge base | Retrieves Kaggle/arXiv strategies | Implemented |
| End-to-end pipeline | Problem -> Search -> Score -> Debug -> Merge -> Solution | Implemented |

## Project Structure

```
kompeteai/
├── config.py      # MCTS, scoring, RAG, debug, pipeline configs
├── mcts.py        # Monte Carlo Tree Search with UCB1
├── agents.py      # 5 specialized agents
├── scoring.py     # Predictive scoring neural model
├── rag.py         # RAG knowledge base with 7 ML patterns
└── pipeline.py    # End-to-end orchestrator
```

## Quick Start

```python
from kompeteai import KompeteAIPipeline, KompeteAIConfig

pipeline = KompeteAIPipeline(KompeteAIConfig())
result = pipeline.solve("Classify customer churn from transaction data")
print(f"Solution: {result.describe()}")
print(f"Score: {result.score:.4f}")
```

## Testing

```bash
pip install -e ".[dev]"
pytest tests/ -v  # 34 tests
```

## License

MIT - Unofficial implementation.
