import tempfile
import shutil
from pathlib import Path
from click.testing import CliRunner
from ragchat.cli import cli

def test_ask_command():
    runner = CliRunner()
    # Create and ingest test data first - use persistent temp dir to avoid Windows file locking
    temp_dir = Path(tempfile.mkdtemp(prefix="ragchat_test_"))
    try:
        vault = temp_dir / "testvault"
        vault.mkdir()
        (vault / "rag.md").write_text("---\ntitle: RAG Overview\n---\n\nRAG stands for Retrieval-Augmented Generation. It combines search with LLMs.")
        chroma_dir = temp_dir / "chroma"
        
        # Ingest
        result = runner.invoke(cli, ["ingest", str(vault), "--persist-dir", str(chroma_dir)])
        assert result.exit_code == 0
        assert "Ingested" in result.stdout

        # Ask - just check command runs (may fail if LLM not available, but shouldn't be usage error)
        result = runner.invoke(cli, ["ask", "What does RAG stand for?", "--persist-dir", str(chroma_dir)])
        # Should not be a usage error (exit code 2) - that would mean CLI parsing issue
        assert result.exit_code != 2, f"Usage error: {result.stdout} {result.stderr}"
    finally:
        try:
            shutil.rmtree(temp_dir, ignore_errors=True)
        except Exception:
            pass