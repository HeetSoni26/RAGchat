from pathlib import Path
from typing import List, Optional
from langchain_chroma import Chroma
from langchain_core.documents import Document as LCDocument
from ragchat.embeddings import get_embedding_model
from ragchat.config import settings
from ragchat.loaders.base import Document

class VectorStore:
    def __init__(self, persist_dir: Path, collection_name: str = "ragchat"):
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self._vs = Chroma(
            persist_directory=str(persist_dir),
            collection_name=collection_name,
            embedding_function=get_embedding_model(),
        )

    def add_documents(self, docs: List[Document]) -> None:
        lc_docs = [LCDocument(page_content=d.page_content, metadata=d.metadata) for d in docs]
        self._vs.add_documents(lc_docs)

    def similarity_search(self, query: str, k: int = 5) -> List[Document]:
        results = self._vs.similarity_search(query, k=k)
        return [Document(page_content=r.page_content, metadata=r.metadata) for r in results]

    def as_retriever(self, k: int = 5):
        return self._vs.as_retriever(search_kwargs={"k": k})