from ragchat.loaders.base import Document
from ragchat.splitter import split_documents

def test_split_preserves_metadata():
    doc = Document(page_content="A " * 1000, metadata={"source": "test.md", "page": 1})
    chunks = split_documents([doc], chunk_size=200, chunk_overlap=50)
    assert len(chunks) >= 4
    for c in chunks:
        assert c.metadata["source"] == "test.md"
        assert c.metadata["page"] == 1
        assert "chunk_index" in c.metadata

def test_split_respects_overlap():
    doc = Document(page_content="X" * 500, metadata={})
    chunks = split_documents([doc], chunk_size=200, chunk_overlap=50)
    # overlapping chunks should share ~50 chars
    assert chunks[0].page_content[-50:] == chunks[1].page_content[:50]