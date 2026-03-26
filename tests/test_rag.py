"""Tests for RAG knowledge base."""
import pytest
from kompeteai.rag import KnowledgeBase, KnowledgeEntry, create_default_knowledge_base


class TestKnowledgeBase:
    def test_default_kb(self):
        kb = create_default_knowledge_base()
        assert len(kb) >= 7

    def test_retrieve(self):
        kb = create_default_knowledge_base()
        results = kb.retrieve("xgboost hyperparameter tuning tabular")
        assert len(results) > 0
        assert results[0].score > 0

    def test_domain_boost(self):
        kb = create_default_knowledge_base()
        r1 = kb.retrieve("feature engineering", domain="tabular")
        r2 = kb.retrieve("feature engineering", domain="image")
        # Tabular domain should boost tabular entries
        if r1 and r2:
            assert r1[0].score >= r2[0].score

    def test_empty_query(self):
        kb = create_default_knowledge_base()
        results = kb.retrieve("")
        assert isinstance(results, list)

    def test_add(self):
        kb = KnowledgeBase()
        kb.add(KnowledgeEntry("t1", "Test", "kaggle", "tabular", "test", "desc"))
        assert len(kb) == 1
