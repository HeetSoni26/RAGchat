import pytest
from ragchat.embeddings import get_embedding_model
from ragchat.config import settings

def test_embedding_model_loads():
    emb = get_embedding_model(settings.embedding_model, settings.ollama_base_url)
    vec = emb.embed_query("hello world")
    assert isinstance(vec, list)
    assert len(vec) > 0
    assert all(isinstance(x, float) for x in vec)