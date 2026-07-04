from ragchat.loaders.base import Document
from ragchat.retriever import HybridRetriever

def test_hybrid_retriever_returns_scored_docs():
    docs = [
        Document(page_content="Python is a programming language", metadata={"source": "a.md"}),
        Document(page_content="Snake python constricts prey", metadata={"source": "b.md"}),
    ]
    retriever = HybridRetriever(docs)
    results = retriever.retrieve("programming language", top_k=2)
    assert len(results) == 2
    # first result should be the programming one
    assert "programming" in results[0].page_content
    assert "score" in results[0].metadata