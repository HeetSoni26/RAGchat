import pytest
from pathlib import Path
from ragchat.config import Settings

def test_config_loads_defaults():
    s = Settings()
    assert s.chroma_persist_dir == Path("./data/chroma")
    assert s.embedding_model == "nomic-embed-text"
    assert s.llm_model == "llama3.1:8b"
    assert s.chunk_size == 800
    assert s.chunk_overlap == 100
    assert s.top_k == 5