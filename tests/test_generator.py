from ragchat.loaders.base import Document
from ragchat.generator import AnswerGenerator
from ragchat.config import settings

def test_generator_cites_sources():
    docs = [
        Document(page_content="RAG stands for Retrieval-Augmented Generation.", metadata={"source": "a.md", "page": 1}),
        Document(page_content="It combines retrieval with LLMs.", metadata={"source": "b.md", "page": 2}),
    ]
    gen = AnswerGenerator(model=settings.llm_model)
    answer = gen.generate("What is RAG?", docs)
    assert "RAG" in answer.text
    assert "[1]" in answer.text or "[a.md]" in answer.text
    assert len(answer.citations) >= 1