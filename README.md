#  Dynamic Hypothesis Generator

A **Streamlit-based research assistant** that generates **structured, high-quality research hypotheses** dynamically from any question.  
It combines **retrieval of scientific evidence** (via arXiv API or FAISS) with **language models (Flan-T5)** to produce grounded, diverse hypotheses.

---

##  Features
- **Dynamic Hypothesis Generation**  
  Input any research-style question (e.g., “Does meditation reduce anxiety in university students?”) and get a **polished, structured hypothesis** with study design, intervention, comparator, outcomes, and expected effect size.

- **Evidence-Aware Prompts**  
  Retrieves relevant documents from:
  - **arXiv API** (live scientific papers)  
  - **FAISS index** (local documents)  

- **Improved Retrieval (NEW)**  
  - **Maximal Marginal Relevance (MMR):** ensures retrieved evidence is **diverse**, not repetitive.  
  - **Lambda parameter:** balance between relevance vs. novelty.  
  - **Stochastic shuffling:** option to shuffle top results for fresh context each run.  

- **Interactive Streamlit UI**  
  - Choose model (`flan-t5-base`, `flan-t5-small`).  
  - Toggle CPU vs. CUDA.  
  - Control retrieval (`fetch_k`, `use_mmr`, `shuffle_top_n`).  
  - Inspect retrieved evidence.  
  - Download results as JSON.  

---

##  Installation

Clone the repo:
```bash
git clone https://github.com/<your-username>/hypothesis_generator.git
cd hypothesis_generator
