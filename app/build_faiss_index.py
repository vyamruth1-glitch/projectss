# build_faiss_index.py
import json
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss

DOCS_PATH = "docs.json"
INDEX_PATH = "faiss_index.faiss"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

def main():
    print("Loading docs from", DOCS_PATH)
    with open(DOCS_PATH, "r", encoding="utf-8") as f:
        docs = json.load(f)
    texts = [d.get("text", "") for d in docs]
    print(f"Loaded {len(texts)} documents. Loading embedder '{EMBED_MODEL_NAME}'...")
    model = SentenceTransformer(EMBED_MODEL_NAME)
    print("Encoding documents (this may take a few seconds)...")
    embs = model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
    print("Embeddings shape:", embs.shape)
    # Normalize for cosine similarity (so inner product ~ cosine)
    faiss.normalize_L2(embs)
    dim = embs.shape[1]
    print(f"Building FAISS IndexFlatIP with dim={dim} ...")
    index = faiss.IndexFlatIP(dim)
    index.add(embs.astype("float32"))
    faiss.write_index(index, INDEX_PATH)
    print("Wrote FAISS index to", INDEX_PATH)
    print("Done.")

if __name__ == "__main__":
    main()
