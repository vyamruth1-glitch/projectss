# app/retrieval.py
# Robust arXiv-only retriever with optional MMR diversity and small stochasticity.
# Backwards-compatible __init__ signature for your existing app.

import re
import time
import arxiv
import numpy as np
from sentence_transformers import SentenceTransformer, util


class Retriever:
    """
    arXiv-only retriever (robust) using arxiv.Search(...).results().
    Backwards-compatible __init__ signature for the existing app.
    """

    def __init__(self, use_arxiv=True, use_semanticscholar=False, domain_csv=None, embed_model='all-MiniLM-L6-v2'):
        self.use_arxiv = use_arxiv
        self.use_semanticscholar = use_semanticscholar
        self.domain_csv = domain_csv
        # instantiate embedder once
        try:
            self.embedder = SentenceTransformer(embed_model)
        except Exception as e:
            print("[Retriever] SentenceTransformer init failed:", repr(e))
            self.embedder = None

    def _clean_query(self, q: str):
        if not q:
            return q
        q = q.strip()
        # remove surrounding double or single quotes if present
        if (q.startswith('"') and q.endswith('"')) or (q.startswith("'") and q.endswith("'")):
            q = q[1:-1].strip()
        # collapse multiple spaces
        q = re.sub(r'\s+', ' ', q)
        return q

    def _fetch_arxiv(self, query, fetch_k=50):
        """Fetch up to fetch_k results from arXiv using two strategies. Uses Search.results() for compatibility."""
        results = []
        if not query:
            return results

        # Strategy A: title OR abstract search (phrase)
        try:
            q_clean = self._clean_query(query)
            search_query = f'ti:"{q_clean}" OR abs:"{q_clean}"'
            print(f"[Retriever] arXiv strategy A query: {search_query}")
            search = arxiv.Search(query=search_query, max_results=fetch_k, sort_by=arxiv.SortCriterion.Relevance)
            for r in search.results():
                results.append({
                    'title': r.title,
                    'abstract': (r.summary or '').replace('\n', ' ').strip(),
                    'url': getattr(r, 'entry_id', '') or getattr(r, 'id', '')
                })
        except Exception as e:
            print("[Retriever] arXiv strategy A failed:", repr(e))

        # Strategy B: raw query (fallback)
        if len(results) == 0:
            try:
                search_query = self._clean_query(query)
                print(f"[Retriever] arXiv strategy B query: {search_query}")
                search = arxiv.Search(query=search_query, max_results=fetch_k, sort_by=arxiv.SortCriterion.Relevance)
                for r in search.results():
                    results.append({
                        'title': r.title,
                        'abstract': (r.summary or '').replace('\n', ' ').strip(),
                        'url': getattr(r, 'entry_id', '') or getattr(r, 'id', '')
                    })
            except Exception as e:
                print("[Retriever] arXiv strategy B failed:", repr(e))

        print(f"[Retriever] fetched {len(results)} raw arXiv results")
        return results

    def retrieve(self, query, top_k=5, fetch_k=100, use_mmr=True, lambda_param=0.6, shuffle_top_n=0):
        """
        Retrieve top_k documents relevant to query with diversity.
        - fetch_k: how many papers to fetch from arXiv before reranking.
        - use_mmr: if True, apply Maximal Marginal Relevance for diversity.
        - lambda_param: trade-off between relevance (to query) and diversity.
        - shuffle_top_n: randomly shuffle top N results to add stochasticity.
        """
        if not self.use_arxiv:
            return []

        q_clean = self._clean_query(query)
        if not q_clean:
            return []

        docs = self._fetch_arxiv(q_clean, fetch_k=fetch_k)
        if not docs:
            print("[Retriever] No docs retrieved from arXiv.")
            return []

        # build text to embed: title + abstract (trimmed for speed)
        texts = [(d.get('title', '') + '. ' + (d.get('abstract', '') or ''))[:2000] for d in docs]

        # If embedder missing, fallback to simple name-based filtering
        if self.embedder is None:
            print("[Retriever] No embedder available — returning first top_k results from arXiv order.")
            return docs[:top_k]

        try:
            # compute embeddings (as torch tensors)
            embeddings = self.embedder.encode(texts, convert_to_tensor=True, show_progress_bar=False)
            q_emb = self.embedder.encode(q_clean, convert_to_tensor=True)

            # cosine similarities: resulting tensor -> numpy
            sims_tensor = util.cos_sim(q_emb, embeddings)[0]  # shape: (N,)
            sims = sims_tensor.detach().cpu().numpy()

            if use_mmr:
                # ---- MMR selection ----
                selected_idxs = []
                N = len(docs)
                cand_idxs = list(range(N))
                sims_to_query = sims

                # select most relevant first
                first_idx = int(np.argmax(sims_to_query))
                selected_idxs.append(first_idx)

                # greedy MMR loop
                while len(selected_idxs) < top_k and len(selected_idxs) < N:
                    best_score = -1e9
                    best_idx = None
                    for i in cand_idxs:
                        if i in selected_idxs:
                            continue
                        sim_to_query = float(sims_to_query[i])
                        if selected_idxs:
                            # compute similarity of candidate i to each already selected
                            # util.cos_sim accepts tensors: embeddings[i] and embeddings[selected_idxs]
                            # result is a tensor of shape (len(selected_idxs),)
                            sim_vec = util.cos_sim(embeddings[i], embeddings[selected_idxs])
                            # take the maximum similarity to selected (redundancy penalty)
                            sim_to_selected = float(sim_vec.max().detach().cpu().item())
                        else:
                            sim_to_selected = 0.0
                        score = lambda_param * sim_to_query - (1 - lambda_param) * sim_to_selected
                        if score > best_score:
                            best_score = score
                            best_idx = i
                    if best_idx is None:
                        break
                    selected_idxs.append(best_idx)
            else:
                # vanilla top-k by similarity
                selected_idxs = list(np.argsort(-sims)[:top_k])

            # optional small shuffle among top N
            if shuffle_top_n and len(selected_idxs) > 1:
                n = min(shuffle_top_n, len(selected_idxs))
                head = selected_idxs[:n]
                np.random.shuffle(head)
                selected_idxs = list(head) + selected_idxs[n:]

            final_idxs = selected_idxs[:top_k]
            selected = [docs[i] for i in final_idxs]
            print(f"[Retriever] returning {len(selected)} docs (MMR={use_mmr}, shuffle={shuffle_top_n})")
            return selected

        except Exception as e:
            print("[Retriever] embedding/rerank failed:", repr(e))
            # fallback: return first top_k retrieved by arXiv order
            return docs[:top_k]


# Example quick test (uncomment to run directly)
# if __name__ == "__main__":
#     r = Retriever()
#     res = r.retrieve("vitamin D supplementation depression adolescents", top_k=5, fetch_k=80, use_mmr=True, shuffle_top_n=2)
#     for i, d in enumerate(res):
#         print(i+1, d['title'])
