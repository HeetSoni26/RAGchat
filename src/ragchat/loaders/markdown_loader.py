import frontmatter
from pathlib import Path
from typing import List
from ragchat.loaders.base import BaseLoader, Document

class MarkdownLoader(BaseLoader):
    def load(self, source: Path) -> List[Document]:
        fm = frontmatter.Frontmatter()
        result = fm.read_file(source)
        attrs = result["attributes"] or {}
        body = result["body"] or ""
        # If no frontmatter and body is empty, read the whole file
        if not attrs and not body:
            body = source.read_text(encoding="utf-8")
        return [Document(
            page_content=body,
            metadata={**attrs, "source": str(source), "type": "markdown"}
        )]