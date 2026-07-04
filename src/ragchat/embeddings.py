from langchain_ollama import OllamaEmbeddings
from ragchat.config import settings

def get_embedding_model(model_name: str | None = None, base_url: str | None = None):
    return OllamaEmbeddings(
        model=model_name or settings.embedding_model,
        base_url=base_url or settings.ollama_base_url,
    )