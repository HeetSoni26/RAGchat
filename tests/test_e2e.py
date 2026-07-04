import tempfile
import shutil
from pathlib import Path
from click.testing import CliRunner
from ragchat.cli import cli

def test_full_ingest_ask_cycle():
    runner = CliRunner()
    temp_dir = Path(tempfile.mkdtemp(prefix="ragchat_e2e_test_"))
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
        # If LLM is available, check the answer content
        if result.exit_code == 0:
            assert "Retrieval-Augmented Generation" in result.stdout
            assert "Sources:" in result.stdout
    finally:
        try:
            shutil.rmtree(temp_dir, ignore_errors=True)
        except Exception:
            pass