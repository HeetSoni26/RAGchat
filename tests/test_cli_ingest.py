import tempfile
from pathlib import Path
from click.testing import CliRunner
from ragchat.cli import cli

def test_ingest_command():
    runner = CliRunner()
    with tempfile.TemporaryDirectory() as d:
        vault = Path(d) / "testvault"
        vault.mkdir()
        (vault / "note.md").write_text("# Test\n\n" + "Content here. " * 200)
        # Use isolated temp chroma dir
        result = runner.invoke(cli, ["ingest", str(vault), "--persist-dir", "./data/test_chroma"])
        assert result.exit_code == 0
        assert "Ingested" in result.stdout