from sentence_transformers import SentenceTransformer

def get_embedder(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name, device="cpu")
