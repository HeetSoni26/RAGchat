import click
from pathlib import Path
from rich.console import Console
from ragchat.loaders import load_path
from ragchat.splitter import split_documents
from ragchat.vectorstore import VectorStore
from ragchat.generator import AnswerGenerator
from ragchat.retriever import HybridRetriever
from ragchat.config import settings

console = Console()

@click.group()
def cli():
    """Personal RAG chatbot"""
    pass

@cli.command()
@click.argument("source", type=click.Path(exists=True, path_type=Path))
@click.option("--persist-dir", type=click.Path(path_type=Path), default=settings.chroma_persist_dir, help="Chroma persist directory")
@click.option("--collection", default="ragchat", help="Collection name")
@click.option("--chunk-size", default=settings.chunk_size, help="Chunk size")
@click.option("--chunk-overlap", default=settings.chunk_overlap, help="Chunk overlap")
def ingest(source: Path, persist_dir: Path, collection: str, chunk_size: int, chunk_overlap: int):
    """Ingest documents into the vector store."""
    console.print(f"[cyan]Loading documents from {source}...[/cyan]")
    docs = load_path(source)
    console.print(f"Loaded {len(docs)} document(s)")

    console.print("[cyan]Splitting into chunks...[/cyan]")
    chunks = split_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    console.print(f"Created {len(chunks)} chunk(s)")

    console.print("[cyan]Embedding and storing...[/cyan]")
    vs = VectorStore(persist_dir=persist_dir, collection_name=collection)
    vs.add_documents(chunks)
    console.print(f"[green]Ingested {len(chunks)} chunks into {persist_dir}/{collection}[/green]")

@cli.command()
@click.argument("question", type=str)
@click.option("--persist-dir", type=click.Path(path_type=Path), default=settings.chroma_persist_dir, help="Chroma persist directory")
@click.option("--collection", default="ragchat", help="Collection name")
@click.option("--top-k", default=settings.top_k, help="Number of chunks to retrieve")
@click.option("--rerank-top-n", default=settings.rerank_top_n, help="Number of chunks after rerank")
def ask(question: str, persist_dir: Path, collection: str, top_k: int, rerank_top_n: int):
    """Ask a question against your ingested documents."""
    console.print(f"[cyan]Querying: {question}[/cyan]")
    vs = VectorStore(persist_dir=persist_dir, collection_name=collection)

    # Retrieve via vectorstore
    retrieved = vs.similarity_search(question, k=top_k)
    if not retrieved:
        console.print("[yellow]No relevant documents found.[/yellow]")
        return

    # Rerank with hybrid retriever
    retriever = HybridRetriever(retrieved)
    reranked = retriever.retrieve(question, top_k=top_k, rerank_top_n=rerank_top_n)

    # Generate answer
    gen = AnswerGenerator()
    answer = gen.generate(question, reranked)

    console.print("\n[bold green]Answer:[/bold green]")
    console.print(answer.text)
    console.print("\n[bold]Sources:[/bold]")
    for c in answer.citations:
        src = c["source"] or "unknown"
        page = c["page"] or "?"
        console.print(f"  [{c['index']}] {src} (page {page})")

def main():
    cli()

if __name__ == "__main__":
    main()