from dataclasses import dataclass
from typing import List, Optional
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from ragchat.loaders.base import Document
from ragchat.config import settings

@dataclass
class Answer:
    text: str
    citations: List[dict]  # [{"source": "...", "page": 1, "chunk_index": 0}]

SYSTEM_PROMPT = """You are a precise assistant that answers ONLY from the provided context.
If the context doesn't contain the answer, say "I don't know based on your documents."
Cite sources inline using [source:page] format. Be concise."""

USER_PROMPT = """Question: {question}

Context:
{context}

Answer:"""

class AnswerGenerator:
    def __init__(self, model: str | None = None, base_url: str | None = None):
        self.llm = ChatOllama(
            model=model or settings.llm_model,
            base_url=base_url or settings.ollama_base_url,
            temperature=0.1,
        )
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("user", USER_PROMPT),
        ])
        self.chain = self.prompt | self.llm | StrOutputParser()

    def _format_context(self, docs: List[Document]) -> str:
        lines = []
        for i, d in enumerate(docs, 1):
            src = d.metadata.get("source", "unknown")
            page = d.metadata.get("page", "?")
            lines.append(f"[{i}] {d.page_content}\n(Source: {src}, Page: {page})")
        return "\n\n".join(lines)

    def generate(self, question: str, docs: List[Document]) -> Answer:
        context = self._format_context(docs)
        text = self.chain.invoke({"question": question, "context": context})
        # Extract citations from metadata
        citations = []
        for i, d in enumerate(docs, 1):
            citations.append({
                "index": i,
                "source": d.metadata.get("source"),
                "page": d.metadata.get("page"),
                "chunk_index": d.metadata.get("chunk_index"),
            })
        return Answer(text=text, citations=citations)