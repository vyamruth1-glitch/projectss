# test_faiss_search.py
import json
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

DOCS_PATH = "docs.json"
INDEX_PATH = "faiss_index.faiss"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"

def main():
    with open(DOCS_PATH, "r", encoding="utf-8") as f:
        docs = json.load(f)
    model = SentenceTransformer(EMBED_MODEL_NAME)
    index = faiss.read_index(INDEX_PATH)
    query = input("Enter test query: ").strip()
    qv = model.encode([query], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(qv)
    D, I = index.search(qv, 3)  # top-3
    print("Top results:")
    for score, idx in zip(D[0], I[0]):
        if idx < 0 or idx >= len(docs): continue
        d = docs[idx]
        print(f"- id={d.get('id')} title={d.get('title')} score={score:.4f}")
        print("  snippet:", d.get("text")[:200])
        print()

if __name__ == "__main__":
    main()
