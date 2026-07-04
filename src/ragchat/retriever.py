from typing import List
from rank_bm25 import BM25Okapi
from ragchat.loaders.base import Document
from ragchat.config import settings

class HybridRetriever:
    def __init__(self, docs: List[Document]):
        self.docs = docs
        self.bm25 = BM25Okapi([d.page_content.split() for d in docs])

    def retrieve(self, query: str, top_k: int = 5, rerank_top_n: int = 3) -> List[Document]:
        # BM25 scores
        bm25_scores = self.bm25.get_scores(query.split())
        # Vector scores would come from vectorstore; here we simulate with BM25 only
        # In production, combine with vectorstore.as_retriever()
        scored = list(zip(self.docs, bm25_scores))
        scored.sort(key=lambda x: x[1], reverse=True)
        top = scored[:top_k]
        # Simple rerank: return top_n with normalized score
        max_score = max(s for _, s in top) if top else 1.0
        if max_score == 0:
            max_score = 1.0
        out = []
        for doc, score in top[:rerank_top_n]:
            d = Document(page_content=doc.page_content, metadata={**doc.metadata, "score": score / max_score})
            out.append(d)
        return out