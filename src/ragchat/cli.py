import click
from pathlib import Path
from rich.console import Console
from ragchat.loaders import load_path
from ragchat.splitter import split_documents
from ragchat.vectorstore import VectorStore
from ragchat.generator import AnswerGenerator
from ragchat.retriever import HybridRetriever
from ragchat.config import settings
from ragchat.validate import check_ollama, check_model_available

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

@cli.command()
@click.option("--persist-dir", type=click.Path(path_type=Path), default=settings.chroma_persist_dir, help="Chroma persist directory")
@click.option("--collection", default="ragchat", help="Collection name")
@click.option("--host", default="127.0.0.1", help="Host to bind to")
@click.option("--port", default=7860, help="Port to bind to")
def ui(persist_dir: Path, collection: str, host: str, port: int):
    """Launch the Gradio web UI."""
    from ragchat.ui import create_ui
    demo = create_ui(persist_dir=persist_dir, collection=collection)
    demo.launch(server_name=host, server_port=port)

@cli.command()
@click.option("--ollama-url", default="http://localhost:11434", help="Ollama base URL")
@click.option("--embedding-model", default="nomic-embed-text", help="Embedding model name")
@click.option("--llm-model", default="llama3.1:8b", help="LLM model name")
def doctor(ollama_url: str, embedding_model: str, llm_model: str):
    """Check system requirements."""
    console.print("[cyan]Checking Ollama...[/cyan]")
    if check_ollama(ollama_url):
        console.print("[green]✓ Ollama reachable[/green]")
        if check_model_available(embedding_model, ollama_url):
            console.print(f"[green]✓ Embedding model '{embedding_model}' available[/green]")
        else:
            console.print(f"[yellow]⚠ Embedding model '{embedding_model}' not found (run: ollama pull {embedding_model})[/yellow]")
        if check_model_available(llm_model, ollama_url):
            console.print(f"[green]OK LLM model '{llm_model}' available[/green]")
        else:
            console.print(f"[yellow]⚠ LLM model '{llm_model}' not found (run: ollama pull {llm_model})[/yellow]")
    else:
        console.print(f"[red]✗ Ollama not reachable at {ollama_url}[/red]")
        console.print("Start Ollama: `ollama serve`")

def main():
    cli()

if __name__ == "__main__":
    main()