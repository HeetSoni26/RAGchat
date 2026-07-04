from ragchat.validate import check_ollama

def test_check_ollama_returns_bool():
    # Just tests it runs without error
    result = check_ollama("http://localhost:11434")
    assert isinstance(result, bool)