# app/generator.py
import re
import time
import difflib
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from prompt_templates import compose_prompt

class HypothesisGenerator:
    def __init__(self, model_name='google/flan-t5-base', device=None):
        self.model_name = model_name
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        # load tokenizer & model lazily to fail fast at startup
        print(f"[Generator] loading {self.model_name} on {self.device}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=True)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()
        print(f"[Generator] loaded {self.model_name}")

    def _generate_raw(self, prompt, num_return_sequences=1, max_new_tokens=220, temperature=0.9, top_p=0.9):
        inputs = self.tokenizer(prompt, return_tensors='pt', truncation=True, max_length=1024).to(self.device)
        # Sampling enabled for creativity
        outputs = self.model.generate(
            **inputs,
            do_sample=True,
            temperature=float(temperature),
            top_p=float(top_p),
            top_k=50,
            repetition_penalty=1.05,
            max_new_tokens=int(max_new_tokens),
            num_return_sequences=int(num_return_sequences)
        )
        texts = [self.tokenizer.decode(o, skip_special_tokens=True).strip() for o in outputs]
        return texts

    def _extract_numbered(self, text):
        """
        Extract numbered 'N. Hypothesis:' blocks. Returns list of hypothesis strings.
        """
        hyps = []
        # Normalize newlines
        normalized = text.replace('\r\n', '\n').strip()
        # Try capturing numbered blocks like "1. Hypothesis: ... 2. Hypothesis: ..."
        pattern = re.compile(r'\d+\.\s*Hypothesis[:\-]?\s*(.*?)(?=(?:\n\d+\.|$))', flags=re.I | re.S)
        matches = pattern.findall(normalized)
        for m in matches:
            h = m.strip()
            # take only the first sentence (still allow parentheses)
            h = re.split(r'(?<=[.!?])\s+', h)[0].strip()
            if h:
                hyps.append(h)
        # Fallback: if none extracted, try lines that start with "Hypothesis:"
        if not hyps:
            for line in normalized.splitlines():
                m2 = re.match(r'\s*Hypothesis[:\-]?\s*(.*)', line, flags=re.I)
                if m2:
                    h = m2.group(1).strip()
                    h = re.split(r'(?<=[.!?])\s+', h)[0].strip()
                    if h:
                        hyps.append(h)
        return hyps

    def _has_measurable(self, text):
        if not text:
            return False
        if re.search(r'\d', text):
            return True
        if re.search(r'\b(percent|%|rate|incidence|per 100|per 1000|CV|coefficient of variation|score|reduction|increase|odds ratio|IRR)\b', text, flags=re.I):
            return True
        return False

    def _is_similar(self, a, b, thresh=0.78):
        # simple similarity using SequenceMatcher ratio
        a_s = re.sub(r'\W+', ' ', a.lower())
        b_s = re.sub(r'\W+', ' ', b.lower())
        ratio = difflib.SequenceMatcher(None, a_s, b_s).ratio()
        return ratio >= thresh

    def _filter_unique_measurable(self, candidates, required):
        chosen = []
        for c in candidates:
            c_clean = c.strip()
            if not c_clean:
                continue
            if any(self._is_similar(c_clean, s) for s in chosen):
                continue
            if not self._has_measurable(c_clean):
                continue
            chosen.append(c_clean)
            if len(chosen) >= required:
                break
        return chosen

    def _rewrite_add_measure(self, hypothesis):
        """
        Ask the model to rewrite a hypothesis to include a measurable outcome if missing.
        Uses a short templated prompt.
        """
        prompt = (
            "Rewrite the following single-sentence scientific hypothesis so that it explicitly includes a measurable outcome "
            "(for example: 'reduces falls per 100 person-months by 25%', 'reduces step-time CV by 15%'). "
            "Keep it a single concise sentence and avoid invented brand names.\n\n"
            "Original: " + hypothesis + "\n\nRewritten Hypothesis:"
        )
        outs = self._generate_raw(prompt, num_return_sequences=1, max_new_tokens=120, temperature=0.8, top_p=0.9)
        if not outs:
            return hypothesis
        out = outs[0]
        # try to extract first sentence
        out_sent = re.split(r'(?<=[.!?])\s+', out.strip())[0]
        out_sent = re.sub(r'^\s*Rewritten Hypothesis[:\-]?\s*', '', out_sent, flags=re.I).strip()
        return out_sent

    def generate(self, user_query, context_docs=None, num_hypotheses=3):
        """
        Signature matches app.py usage: generate(prompt, context_docs=docs, num_hypotheses=n)
        Returns a list of hypothesis strings (each a single sentence).
        """
        # Build context snippet
        context = ''
        if context_docs:
            snippets = []
            for d in context_docs[:6]:
                t = d.get('title', '')
                a = d.get('abstract', '') or ''
                snippets.append((t + '. ' + a)[:400])
            context = " ".join(snippets[:3])

        prompt = compose_prompt(user_query, context=context, num=num_hypotheses)

        # Try a few rounds to collect enough unique measurable hypotheses
        collected = []
        attempts = 0
        while len(collected) < num_hypotheses and attempts < 6:
            attempts += 1
            # generate multiple candidate sequences to increase variety
            num_return = 3
            try:
                raws = self._generate_raw(prompt, num_return_sequences=num_return, max_new_tokens=220, temperature=0.9, top_p=0.92)
            except Exception as e:
                # fallback less creative
                raws = self._generate_raw(prompt, num_return_sequences=1, max_new_tokens=220, temperature=0.7, top_p=0.95)

            candidates = []
            for r in raws:
                ext = self._extract_numbered(r)
                if ext:
                    candidates.extend(ext)
                else:
                    # if no numbered output, split by sentences and consider sentences beginning with typical terms
                    sents = [s.strip() for s in re.split(r'(?<=[.!?])\s+', r) if s.strip()]
                    for s in sents:
                        if len(s.split()) > 6:
                            candidates.append(s)

            # try to filter unique measurable ones
            filtered = self._filter_unique_measurable(candidates, num_hypotheses - len(collected))
            for f in filtered:
                # check similarity vs existing collected
                if not any(self._is_similar(f, c) for c in collected):
                    collected.append(f)
                    if len(collected) >= num_hypotheses:
                        break

            # If still short, attempt rewrite of non-measurable candidates to add measurable outcome
            if len(collected) < num_hypotheses:
                # take candidates that are not similar and try rewrite
                for cand in candidates:
                    if len(collected) >= num_hypotheses:
                        break
                    if any(self._is_similar(cand, c) for c in collected):
                        continue
                    if self._has_measurable(cand):
                        if not any(self._is_similar(cand, c2) for c2 in collected):
                            collected.append(cand)
                            continue
                    # rewrite to add measurement
                    rewritten = self._rewrite_add_measure(cand)
                    if rewritten and self._has_measurable(rewritten) and not any(self._is_similar(rewritten, c) for c in collected):
                        collected.append(rewritten)

            time.sleep(0.2)

        # If still not enough, create conservative fallbacks from query with a template
        while len(collected) < num_hypotheses:
            fallback = f"{user_query.strip().rstrip('?')} — HYPOTHESIS: A controlled intervention (e.g., progressive resistance, 3x/week, 12 weeks) will reduce falls per 100 person-months by X% compared with control."
            collected.append(fallback)
        # ensure exact number requested
        final = collected[:num_hypotheses]
        # canonicalize: strip trailing garbage, ensure single sentence
        normalized = []
        for item in final:
            s = item.strip()
            if not re.search(r'^(hypothesis[:\-]?)', s, flags=re.I):
                # make sure it reads as a hypothesis sentence
                s = s
            # take first sentence
            s = re.split(r'(?<=[.!?])\s+', s)[0].strip()
            # prepend HYPOTHESIS: if absent
            if not re.match(r'^\s*HYPOTHESIS[:\-]?', s, flags=re.I):
                s = "HYPOTHESIS: " + s
            # tidy numeric garbage
            s = re.sub(r'\s+\d+$', '', s).strip()
            normalized.append(s)
        return normalized
