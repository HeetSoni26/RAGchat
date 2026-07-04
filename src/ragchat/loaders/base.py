from dataclasses import dataclass
from pathlib import Path
from typing import List

@dataclass
class Document:
    page_content: str
    metadata: dict

class BaseLoader:
    def load(self, source: Path) -> List[Document]:
        raise NotImplementedError