"""
Neural components (PRETRAINED, used for INFERENCE ONLY - no training or fine-tuning
is performed in this project):

* T5Corrector  - a T5 sequence-to-sequence model fine-tuned for grammatical error
                 correction by its authors (default: vennify/t5-base-grammar-correction,
                 trained on JFLEG). Input "grammar: <sentence>" -> corrected sentence.
* LMScorer     - GPT-2 causal language model used to measure sentence fluency
                 (total log-probability). Used by the over-correction guard.
* LanguageToolEngine - rule-based baseline (LanguageTool, run locally via Java).
"""
from __future__ import annotations

import os
import threading
from functools import lru_cache
from typing import List

GEC_MODEL = os.environ.get("GEC_MODEL", "vennify/t5-base-grammar-correction")
GEC_PREFIX = os.environ.get("GEC_PREFIX", "grammar: ")
LM_MODEL = os.environ.get("LM_MODEL", "gpt2")

_lock = threading.Lock()


def get_device():
    """'cuda' when a GPU is available (e.g. Prayogshala GPU lab), else 'cpu'.
    Override with the environment variable GEC_DEVICE=cpu|cuda."""
    import torch
    want = os.environ.get("GEC_DEVICE")
    if want:
        return want
    return "cuda" if torch.cuda.is_available() else "cpu"


class T5Corrector:
    def __init__(self, model_name: str = GEC_MODEL, prefix: str = GEC_PREFIX):
        import torch
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        torch.set_num_threads(max(1, os.cpu_count() or 1))
        self.torch = torch
        self.name = model_name
        self.prefix = prefix
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.device = get_device()
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def correct_batch(self, sentences: List[str], num_beams: int = 4, batch_size: int = 8) -> List[str]:
        outs: List[str] = []
        for i in range(0, len(sentences), batch_size):
            chunk = sentences[i:i + batch_size]
            enc = self.tok([self.prefix + s for s in chunk], return_tensors="pt", padding=True,
                           truncation=True, max_length=256).to(self.device)
            with self.torch.no_grad(), _lock:
                gen = self.model.generate(**enc, num_beams=num_beams, max_length=256, early_stopping=True)
            outs.extend(self.tok.batch_decode(gen, skip_special_tokens=True))
        return [o.strip() for o in outs]

    def correct(self, sentence: str) -> str:
        return self.correct_batch([sentence])[0]


class LMScorer:
    """Total log-probability of a sentence under GPT-2 (higher = more fluent)."""

    def __init__(self, model_name: str = LM_MODEL):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.device = get_device()
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @lru_cache(maxsize=4096)
    def score(self, sentence: str) -> float:
        ids = self.tok(self.tok.bos_token + sentence, return_tensors="pt").input_ids.to(self.device)
        with self.torch.no_grad(), _lock:
            logits = self.model(ids).logits
        logp = self.torch.log_softmax(logits[0, :-1], dim=-1)
        tgt = ids[0, 1:]
        return float(logp.gather(1, tgt.unsqueeze(1)).sum())


class LanguageToolEngine:
    """Rule-based baseline: LanguageTool applied with its first suggestion per match."""

    def __init__(self):
        import language_tool_python
        self.tool = language_tool_python.LanguageTool("en-US")

    def check(self, sentence: str):
        return self.tool.check(sentence)

    def correct(self, sentence: str) -> str:
        import language_tool_python
        matches = [m for m in self.tool.check(sentence) if m.replacements
                   and getattr(m, "rule_issue_type", getattr(m, "ruleIssueType", "")) not in ("style", "typographical", "whitespace")]
        return language_tool_python.utils.correct(sentence, matches)


# ---------------------------------------------------------------------------
# Lazily created singletons (models are loaded once, on first use)
# ---------------------------------------------------------------------------
_instances = {}


def get(name: str):
    if name not in _instances:
        with threading.Lock():
            if name not in _instances:
                _instances[name] = {"t5": T5Corrector, "lm": LMScorer, "lt": LanguageToolEngine}[name]()
    return _instances[name]
