import httpx

def check_ollama(base_url: str = "http://localhost:11434") -> bool:
    try:
        resp = httpx.get(f"{base_url}/api/tags", timeout=5.0)
        return resp.status_code == 200
    except Exception:
        return False

def check_model_available(model: str, base_url: str = "http://localhost:11434") -> bool:
    try:
        resp = httpx.post(f"{base_url}/api/show", json={"name": model}, timeout=10.0)
        return resp.status_code == 200
    except Exception:
        return False