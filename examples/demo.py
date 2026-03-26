"""Demo: KompeteAI solving ML problems."""
from kompeteai import *

def main():
    print("=" * 60)
    print("KompeteAI: Autonomous Multi-Agent ML Pipeline Generation")
    print("=" * 60)

    config = KompeteAIConfig(mcts=MCTSConfig(max_iterations=20, max_depth=4))
    pipeline = KompeteAIPipeline(config)

    print("\n--- Problem 1: Tabular Classification ---")
    result = pipeline.solve("Classify customer churn from transaction data", domain="tabular")
    print(f"  Solution: {result.describe()}")
    print(f"  Score: {result.score:.4f}")

    print("\n--- Problem 2: Time Series Regression ---")
    result = pipeline.solve("Predict monthly sales from historical data", domain="timeseries")
    print(f"  Solution: {result.describe()}")
    print(f"  Score: {result.score:.4f}")

    print("\n--- RAG Knowledge Base ---")
    kb = create_default_knowledge_base()
    results = kb.retrieve("xgboost hyperparameter tabular", top_k=2)
    for r in results:
        print(f"  [{r.source}] {r.title} (score: {r.score:.2f})")

    print("\n--- MCTS Search Stats ---")
    for h in pipeline.get_history():
        print(f"  Problem: {h['problem'][:40]}...")
        print(f"    Nodes explored: {h['nodes_explored']}")
        print(f"    Best score: {h['best_score']:.4f}")
        print(f"    Final score: {h['final_score']:.4f}")
        print(f"    Time: {h['elapsed']:.1f}s")

    print("\n--- Predictive Scorer ---")
    scorer = PredictiveScorer()
    states = [PipelineState(model=m) for m in ["RandomForest", "XGBoost", "LightGBM"]]
    scores = scorer.predict_batch(states)
    for s, sc in zip(states, scores):
        print(f"  {s.model}: predicted {sc:.4f}")

    print("\n" + "=" * 60)
    print("Demo complete!")

if __name__ == "__main__":
    main()
