import frontmatter
from pathlib import Path
from typing import List
from ragchat.loaders.base import BaseLoader, Document

class MarkdownLoader(BaseLoader):
    def load(self, source: Path) -> List[Document]:
        fm = frontmatter.Frontmatter()
        result = fm.read_file(source)
        attrs = result["attributes"] or {}
        return [Document(
            page_content=result["body"],
            metadata={**attrs, "source": str(source), "type": "markdown"}
        )]