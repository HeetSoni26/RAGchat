from pathlib import Path
from typing import List
from ragchat.loaders.base import BaseLoader, Document
from ragchat.loaders.pdf_loader import PDFLoader
from ragchat.loaders.markdown_loader import MarkdownLoader
from ragchat.loaders.obsidian_loader import ObsidianLoader

LOADER_MAP = {
    ".pdf": PDFLoader(),
    ".md": MarkdownLoader(),
}

def load_path(path: Path) -> List[Document]:
    if path.is_dir():
        return ObsidianLoader().load(path)
    loader = LOADER_MAP.get(path.suffix.lower())
    if not loader:
        raise ValueError(f"No loader for extension: {path.suffix}")
    return loader.load(path)