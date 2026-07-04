import tempfile
from pathlib import Path
from ragchat.loaders.pdf_loader import PDFLoader
from ragchat.loaders.markdown_loader import MarkdownLoader
from ragchat.loaders.obsidian_loader import ObsidianLoader

def test_pdf_loader_extracts_text():
    import fitz
    import tempfile
    from pathlib import Path
    
    # Create a temporary directory and file path
    with tempfile.TemporaryDirectory() as tmpdir:
        pdf_path = Path(tmpdir) / "test.pdf"
        # Create a proper PDF with text using PyMuPDF
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Hello PDF World")
        doc.save(str(pdf_path))
        doc.close()
        
        docs = PDFLoader().load(pdf_path)
        assert len(docs) >= 1
        assert "page" in docs[0].metadata
        assert "Hello PDF World" in docs[0].page_content

def test_markdown_loader_extracts_frontmatter_and_content():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False) as f:
        f.write("---\ntitle: Test\n---\n\n# Hello\n\nContent here.")
        path = Path(f.name)
    try:
        docs = MarkdownLoader().load(path)
        assert len(docs) == 1
        assert docs[0].metadata["title"] == "Test"
        assert "Hello" in docs[0].page_content
    finally:
        path.unlink(missing_ok=True)

def test_obsidian_loader_walks_vault():
    with tempfile.TemporaryDirectory() as d:
        vault = Path(d)
        (vault / "note1.md").write_text("---\ntags: [tag1]\n---\nNote one")
        (vault / "sub").mkdir()
        (vault / "sub" / "note2.md").write_text("Note two")
        docs = ObsidianLoader().load(vault)
        assert len(docs) == 2
        assert docs[0].metadata["source"].endswith("note1.md")
        assert docs[1].metadata["source"].endswith("note2.md")