import tempfile
from pathlib import Path
from ragchat.loaders.base import Document
from ragchat.vectorstore import VectorStore

def test_vectorstore_add_and_search():
    # Use a persistent temp directory to avoid Windows file locking issues
    import shutil
    temp_dir = Path(tempfile.mkdtemp(prefix="ragchat_test_"))
    try:
        vs = VectorStore(persist_dir=temp_dir, collection_name="test")
        docs = [
            Document(page_content="Apple pie recipe", metadata={"source": "a.md"}),
            Document(page_content="Banana bread guide", metadata={"source": "b.md"}),
        ]
        vs.add_documents(docs)
        results = vs.similarity_search("pie", k=1)
        assert len(results) == 1
        assert "Apple" in results[0].page_content
        assert results[0].metadata["source"] == "a.md"
    finally:
        # Clean up - ChromaDB may hold file handles, so ignore errors
        try:
            shutil.rmtree(temp_dir, ignore_errors=True)
        except Exception:
            pass