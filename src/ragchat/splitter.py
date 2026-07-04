from typing import List
from ragchat.loaders.base import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

def split_documents(
    docs: List[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 100,
) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        keep_separator=True,
    )
    out = []
    for doc in docs:
        texts = splitter.split_text(doc.page_content)
        for i, text in enumerate(texts):
            out.append(Document(
                page_content=text,
                metadata={**doc.metadata, "chunk_index": i, "total_chunks": len(texts)}
            ))
    return out