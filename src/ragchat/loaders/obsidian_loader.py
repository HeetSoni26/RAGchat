from pathlib import Path
from typing import List
from ragchat.loaders.base import BaseLoader, Document
from ragchat.loaders.markdown_loader import MarkdownLoader

class ObsidianLoader(BaseLoader):
    def load(self, source: Path) -> List[Document]:
        md_loader = MarkdownLoader()
        docs = []
        for md_file in source.rglob("*.md"):
            if md_file.is_file():
                docs.extend(md_loader.load(md_file))
        return docs