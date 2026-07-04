import fitz  # pymupdf
from pathlib import Path
from typing import List
from ragchat.loaders.base import BaseLoader, Document

class PDFLoader(BaseLoader):
    def load(self, source: Path) -> List[Document]:
        docs = []
        with fitz.open(source) as pdf:
            for i, page in enumerate(pdf):
                text = page.get_text()
                if text.strip():
                    docs.append(Document(
                        page_content=text,
                        metadata={"source": str(source), "page": i + 1, "type": "pdf"}
                    ))
        return docs