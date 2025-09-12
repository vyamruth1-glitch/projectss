# app_dynamic_hypothesis_final.py
# Run with: streamlit run app_dynamic_hypothesis_final.py

import streamlit as st
import torch, re, json
from typing import Dict, List, Optional, Any
from pathlib import Path

st.set_page_config(page_title="Dynamic Hypothesis Generator (flan-t5-base + FAISS)", layout="wide")
st.title(" Dynamic Research Hypothesis Generator")

# -------------------------
# Intro / Getting Started
# -------------------------
with st.expander("ℹ️ Getting Started (Click to Expand)", expanded=True):
    st.markdown("""
    Welcome to the **Dynamic Research Hypothesis Generator** 🎯

    This tool helps you **turn a research question into a structured, testable hypothesis**.
    It combines:
    - 🔍 Document retrieval (FAISS)  
    - 🤖 A language model (Flan-T5)  
    - 📊 Domain defaults and metrics  

    ### How to use:
    1. Select or type a **research question** (e.g., "Does meditation reduce anxiety in students?").  
    2. Click **Generate Polished Hypothesis**.  
    3. The app will produce a **structured hypothesis** including study design, intervention, outcomes, and effect size.  

    💡 Use the dropdown to quickly load example queries if you’re not sure what to try.
    """)

# -------------------------
# FAISS + Embeddings
# -------------------------
_FAISS_AVAILABLE = False
_EMBED_MODEL = None
_DEBUG_LOGS = []


def log_debug(msg: str):
    global _DEBUG_LOGS
    _DEBUG_LOGS.append(msg)


def try_import_faiss_and_embedder():
    global _FAISS_AVAILABLE, _EMBED_MODEL
    try:
        import faiss
        from sentence_transformers import SentenceTransformer

        _EMBED_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
        _FAISS_AVAILABLE = True
        log_debug("FAISS + embedder initialized successfully.")
    except Exception as e:
        _FAISS_AVAILABLE = False
        _EMBED_MODEL = None
        log_debug(f"FAISS/embedder init failed: {e}")


def embed_query_fn(query: str):
    global _EMBED_MODEL
    try:
        if _EMBED_MODEL is None:
            try_import_faiss_and_embedder()
        if _EMBED_MODEL is None:
            return None
        v = _EMBED_MODEL.encode([query], convert_to_numpy=True)
        import numpy as np, faiss

        v = v.astype("float32")
        faiss.normalize_L2(v)
        return v[0]
    except Exception as e:
        log_debug(f"Embedding error: {e}")
        return None


def _find_index_and_docs_paths():
    base = Path(__file__).resolve().parent
    candidates = [
        (base / "faiss_index.faiss", base / "docs.json"),
        (base.parent / "faiss_index.faiss", base.parent / "docs.json"),
    ]
    for idxp, docp in candidates:
        if idxp.exists() and docp.exists():
            return str(idxp.resolve()), str(docp.resolve()), True
    return str(candidates[0][0].resolve()), str(candidates[0][1].resolve()), False


def retrieve_docs_from_faiss(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    try:
        import faiss

        idx_path, docs_path, found = _find_index_and_docs_paths()
        log_debug(f"Checking FAISS index/docs at:\n index: {idx_path}\n docs : {docs_path}\n found all files: {found}")
        if not found:
            return []
        with open(docs_path, "r", encoding="utf-8") as f:
            docs = json.load(f)
        index = faiss.read_index(idx_path)
        qv = embed_query_fn(query)
        if qv is None:
            return []
        import numpy as np

        qv = qv.reshape(1, -1).astype("float32")
        D, I = index.search(qv, top_k)
        results = []
        for score, idx in zip(D[0], I[0]):
            if 0 <= idx < len(docs):
                d = docs[idx]
                relevance = max(min(score * 100, 100), 0)  # convert to %
                results.append(
                    {
                        "id": d.get("id", str(idx)),
                        "title": d.get("title", "")[:200],
                        "text": d.get("text", "")[:1200],
                        "score": relevance,
                    }
                )
        return results
    except Exception as e:
        log_debug(f"Retrieval error: {e}")
        return []


def retrieve_docs(query: str, top_k: int = 5) -> List[Dict[str, Any]]:
    try_import_faiss_and_embedder()
    return retrieve_docs_from_faiss(query, top_k)


# -------------------------
# Model loader
# -------------------------
@st.cache_resource(show_spinner=False)
def load_model(model_name="google/flan-t5-base", device="cpu"):
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

    tok = AutoTokenizer.from_pretrained(model_name)
    mod = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    if device == "cuda" and torch.cuda.is_available():
        mod = mod.to("cuda")
    else:
        mod = mod.to("cpu")
    return tok, mod


# -------------------------
# Helpers (population, defaults, metrics, comparator)
# -------------------------
def extract_population(question: str) -> str:
    pops = ["older adults", "adults", "adolescents", "teenagers", "children", "infants",
            "pregnant women", "patients", "students", "young adults", "office workers"]
    q = question.lower()
    for p in pops:
        if p in q:
            return p
    return "relevant participants"


def extract_intervention(question: str) -> str:
    q = question.strip()
    q = re.sub(r"^does\s+", "", q, flags=re.I)
    q = re.sub(r"\?$", "", q).strip()
    return q


def domain_defaults(question: str) -> Dict[str, str]:
    q = question.lower()
    if "sleep" in q:
        return {"timeframe": "4–8 weeks", "effect": "~5–10% change in sleep efficiency (approx.)"}
    if "anxiety" in q or "stress" in q or "mindfulness" in q or "meditation" in q:
        return {"timeframe": "8–12 weeks", "effect": "small-to-moderate reduction (approx.)"}
    if "reading" in q or "math" in q or "learning" in q or "stem" in q or "education" in q:
        return {"timeframe": "one semester (~12–16 weeks)", "effect": "small-to-moderate improvement (Cohen’s d ~0.2–0.5)"}
    if "fitness" in q or "exercise" in q or "adherence" in q:
        return {"timeframe": "12 weeks", "effect": "10–20% relative improvement (approx.)"}
    if "access to higher education" in q:
        return {"timeframe": "12–24 months", "effect": "small-to-moderate absolute increase in enrollment"}
    return {"timeframe": "6–12 months", "effect": "modest-to-moderate, with justification from prior studies"}


def metric_suggestions(question: str) -> str:
    q = question.lower()
    if "anxiety" in q or "stress" in q or "depress" in q or "mindfulness" in q or "meditation" in q:
        return "Perceived Stress Scale (PSS) or STAI; measured at baseline and 8–12 weeks"
    if "sleep" in q or "insomnia" in q:
        return "Sleep efficiency by actigraphy or PSQI; measured over 1–2 weeks pre/post"
    if any(k in q for k in ["stem", "learning", "education", "reading", "math", "comprehension", "test"]):
        return "Standardized test score, GPA, or validated concept inventory; measured pre- and post-intervention"
    if "fitness" in q or "exercise" in q:
        return "VO2max test, or weekly MVPA minutes via accelerometer"
    if "adherence" in q:
        return "Medication adherence % or biomarker improvement"
    return "Validated metric appropriate to outcome"


def suggest_comparator(question: str) -> str:
    q = question.lower()
    if any(k in q for k in ["does", "effect of", "reduce", "improve", "increase"]):
        if "education" in q or "learning" in q:
            return "Traditional lectures or standard curriculum"
        if "anxiety" in q or "stress" in q or "meditation" in q:
            return "Waitlist or relaxation training control"
        if "sleep" in q:
            return "Sleep hygiene advice or waitlist"
        if "exercise" in q:
            return "Standard exercise advice or usual care"
    return "Standard care / appropriate active comparator"


# -------------------------
# Prompt building
# -------------------------
def build_prompt(user_question: str, retrieved: Optional[List[Dict]] = None) -> str:
    intervention_phrase = extract_intervention(user_question)
    defaults = domain_defaults(user_question)
    metric = metric_suggestions(user_question)
    comparator = suggest_comparator(user_question)

    evidence_block = ""
    if retrieved:
        parts = []
        for r in retrieved[:3]:
            parts.append(f"Source: {r['title']} (relevance={r['score']:.1f}%)\n{r['text'][:500]}")
        evidence_block = "\n\n".join(parts)

    prompt = (
        "You are an expert trial methodologist.\n\n"
        f"QUESTION: {user_question}\n\n"
        f"Intervention phrase to use exactly: \"{intervention_phrase}\".\n"
        f"Recommended timeframe: {defaults['timeframe']}.\n"
        f"Recommended effect size: {defaults['effect']}.\n"
        f"Suggested primary metric: {metric}.\n"
        f"Suggested comparator: {comparator}.\n\n"
    )
    if evidence_block:
        prompt += f"Evidence (summarize, do not copy verbatim):\n{evidence_block}\n\n"
    prompt += (
        "OUTPUT FORMAT:\n"
        "HYPOTHESIS: <one sentence>\n\n"
        "DETAILS:\n"
        "- Study design: <type, duration, blinding>\n"
        "- Intervention: <protocol>\n"
        "- Comparison group: <comparator>\n"
        "- Primary measurable outcome: <metric + method + timeframe>\n"
        "- Secondary outcomes: <list>\n"
        "- Expected effect size and justification: <approximate effect + rationale>\n"
    )
    return prompt


# -------------------------
# Parsing model output
# -------------------------
def parse_model_output(text: str) -> Dict[str, str]:
    fields = {
        "HYPOTHESIS": r"HYPOTHESIS:\s*(.+)",
        "Study design": r"Study design:\s*(.+)",
        "Intervention": r"Intervention:\s*(.+)",
        "Comparison group": r"Comparison group:\s*(.+)",
        "Primary measurable outcome": r"Primary measurable outcome:\s*(.+)",
        "Secondary outcomes": r"Secondary outcomes:\s*(.+)",
        "Expected effect size and justification": r"Expected effect size.+:\s*(.+)",
    }
    out = {}
    for key, pattern in fields.items():
        m = re.search(pattern, text, flags=re.I)
        if m:
            out[key] = m.group(1).strip()
    return out


# -------------------------
# Fallback
# -------------------------
def polished_dynamic_fallback(question: str) -> Dict[str, str]:
    pop = extract_population(question)
    intervention = extract_intervention(question)
    defaults = domain_defaults(question)
    metric = metric_suggestions(question)
    comparator = suggest_comparator(question)
    return {
        "HYPOTHESIS": f"In {pop}, {intervention} will improve the primary outcome compared with {comparator} over {defaults['timeframe']}.",
        "Study design": "Randomized controlled trial (parallel groups), duration: " + defaults["timeframe"],
        "Intervention": intervention,
        "Comparison group": comparator,
        "Primary measurable outcome": metric,
        "Secondary outcomes": "Additional outcomes like retention, satisfaction, or secondary scales",
        "Expected effect size and justification": defaults["effect"],
    }


# -------------------------
# Generation
# -------------------------
def generate_with_model(tok, mod, prompt: str, device_choice="cpu") -> str:
    inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=1024)
    device = "cuda" if device_choice == "cuda" and torch.cuda.is_available() else "cpu"
    input_ids = inputs.input_ids.to(device)
    attn = inputs.attention_mask.to(device)
    outputs = mod.generate(
        input_ids=input_ids,
        attention_mask=attn,
        max_new_tokens=400,
        num_beams=4,
        do_sample=False,
        no_repeat_ngram_size=3,
        early_stopping=True,
    )
    return tok.decode(outputs[0], skip_special_tokens=True)


# -------------------------
# UI
# -------------------------
col1, col2 = st.columns([1, 3])
with col1:
    model_name = st.selectbox("Model", ["google/flan-t5-base", "google/flan-t5-small"], 0)
    device_choice = st.selectbox("Device", ["cpu", "cuda"], 0)
    use_model = st.checkbox("Use model (unchecked → fallback only)", True)
    load_btn = st.button("Load model")

example_queries = [
    "Does daily meditation reduce anxiety in university students?",
    "Does virtual reality-based teaching improve STEM learning outcomes in college students?",
    "Does regular exercise improve sleep quality in older adults?",
    "Does vitamin D supplementation reduce depression in adolescents?",
    "Does AI-based tutoring improve math comprehension in high school students?",
]

with col2:
    selected_example = st.selectbox("💡 Choose an example query (optional):", [""] + example_queries)
    question = st.text_area(
        "Research question / prompt",
        value=selected_example if selected_example else example_queries[1],
        height=140,
        placeholder="Type or select a research question...",
    )

status = st.empty()
tokenizer = model = None
if load_btn and use_model:
    status.info("Loading model…")
    tokenizer, model = load_model(model_name, device_choice)
    status.success("Model loaded.")

if st.button("Generate Polished Hypothesis"):
    status.info("Running pipeline…")
    retrieved = retrieve_docs(question, 5)
    if retrieved:
        st.info(f"Retrieved {len(retrieved)} evidence docs")
        with st.expander("Retrieved evidence (top results)"):
            for r in retrieved:
                st.markdown(f"**{r['title']}** — relevance {r['score']:.1f}%")
                st.write(r["text"][:300])
    else:
        st.warning("No FAISS retrieval found — using fallback only.")

    fallback = polished_dynamic_fallback(question)
    parsed = {}
    if use_model:
        if tokenizer is None or model is None:
            tokenizer, model = load_model(model_name, device_choice)
        prompt = build_prompt(question, retrieved)
        with st.expander("Final prompt sent to LLM"):
            st.code(prompt[:2000])
        model_text = generate_with_model(tokenizer, model, prompt, device_choice)
        with st.expander("Raw model output"):
            st.code(model_text)
        parsed = parse_model_output(model_text)

    merged = {**fallback, **parsed}
    st.markdown("## ✅ Result — Polished Structured Hypothesis")
    for k, v in merged.items():
        if k == "HYPOTHESIS":
            st.markdown(f"**HYPOTHESIS:** {v}")
        else:
            st.markdown(f"- **{k}:** {v}")

    st.download_button("⬇️ Download JSON", json.dumps(merged, indent=2), "hypothesis.json")

    # Detailed explanation
    with st.expander("ℹ️ Explanation of Fields and Terms"):
        st.markdown("""
        ### Guide to the Hypothesis Output
        - **HYPOTHESIS** → One-sentence summary prediction framed as a testable statement.  
        - **Study design** → Type of study (e.g., RCT = Randomized Controlled Trial, the gold standard), duration, blinding.  
        - **Intervention** → What is being tested (e.g., meditation, VR teaching, supplements).  
        - **Comparison group** → The baseline/control group (e.g., placebo, standard care, lectures).  
        - **Primary measurable outcome** → The main variable measured, including metric, method, and timeframe.  
        - **Secondary outcomes** → Extra outcomes that provide context but aren’t the main focus.  
        - **Expected effect size and justification** → Predicted strength of the effect and why (small, medium, large).  

        ### Mini Glossary
        - **RCT (Randomized Controlled Trial)** → Participants are randomly assigned to intervention or control, reducing bias.  
        - **Blinding** → Participants/researchers don’t know who gets which treatment to prevent bias.  
        - **Comparator** → The control or alternative group used for comparison.  
        - **Effect size** → The magnitude of the observed change (small, moderate, or large).  
        - **Outcome measure** → The specific metric used to track change (e.g., anxiety score, GPA, VO2max).  
        """)
