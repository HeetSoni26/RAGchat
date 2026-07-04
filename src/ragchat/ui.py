import gradio as gr
from pathlib import Path
from ragchat.vectorstore import VectorStore
from ragchat.generator import AnswerGenerator
from ragchat.retriever import HybridRetriever
from ragchat.config import settings

def create_ui(persist_dir: Path = settings.chroma_persist_dir, collection: str = "ragchat"):
    vs = VectorStore(persist_dir=persist_dir, collection_name=collection)
    gen = AnswerGenerator()

    def chat(message, history):
        retrieved = vs.similarity_search(message, k=settings.top_k)
        if not retrieved:
            return "I don't have any relevant documents for that."
        retriever = HybridRetriever(retrieved)
        reranked = retriever.retrieve(message, top_k=settings.top_k, rerank_top_n=settings.rerank_top_n)
        answer = gen.generate(message, reranked)
        # Format with citations
        response = answer.text + "\n\n**Sources:**\n"
        for c in answer.citations:
            src = c["source"] or "unknown"
            page = c["page"] or "?"
            response += f"[{c['index']}] {src} (page {page})\n"
        return response

    demo = gr.ChatInterface(
        fn=chat,
        title="Personal RAG Chatbot",
        description="Ask questions about your ingested documents.",
        examples=["What is RAG?", "Summarize my notes on Python"],
    )
    return demo

if __name__ == "__main__":
    create_ui().launch()