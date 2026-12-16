"""
Grammar Error Detection & Correction pipeline (Layer 3: NLP processing engine).

Engines (selectable through the API, also used for the comparative evaluation):
  * "rules"          - spaCy dependency-rule detector + rule fixes only
  * "languagetool"   - LanguageTool (rule-based baseline)
  * "t5"             - pretrained T5 GEC model, raw output (no guard)
  * "hybrid_noguard" - T5 edits + rule fixes, every edit accepted
  * "hybrid"         - T5 edits + rule fixes + OVER-CORRECTION GUARD   (default)

Hybrid flow for one sentence
  1. parse the sentence (spaCy, via ERRANT)            -> tokens, POS, dependencies
  2. rule detector                                      -> high-precision issues
  3. T5 seq2seq model                                   -> candidate correction
  4. ERRANT alignment original vs candidate             -> minimal, typed edits
  5. guard: each model edit is kept only if
       (a) it overlaps an error found by the rules  ("licensed"), or
       (b) applying it raises the GPT-2 log-probability of the sentence by at
           least a margin (larger margins for meaning-changing/risky edits)
  6. rule fixes the model missed are added (fallback)
  7. final ERRANT re-annotation -> categories, character offsets, explanations
"""
from __future__ import annotations

import os
import re
import time
import unicodedata
from typing import Dict, List, Optional

import errant

from . import models
from .classify import errant_to_category, explain
from .rules import detect, RuleIssue

ENGINES = ["hybrid", "t5", "hybrid_noguard", "rules", "languagetool"]
MAX_CHARS = 5000

# guard thresholds (nats of GPT-2 total log-probability); see report section 8
MARGIN = float(os.environ.get("GUARD_MARGIN", 0.0))            # grammatical edits
MARGIN_DELETE = float(os.environ.get("GUARD_MARGIN_DELETE", 1.0))  # pure deletions
MARGIN_RISKY = float(os.environ.get("GUARD_MARGIN_RISKY", 3.0))    # content words / names / numbers
RULE_MARGIN = float(os.environ.get("GUARD_RULE_MARGIN", -2.0))     # rule fallback (rules are high precision)
CONTENT_TYPES = {"NOUN", "VERB", "ADJ", "ADV", "OTHER", "SPELL", "CONJ"}


class InputError(ValueError):
    pass


# ----------------------------------------------------------------------------
# Pre-processing
# ----------------------------------------------------------------------------
def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = (text.replace("’", "'").replace("‘", "'")
                .replace("“", '"').replace("”", '"'))
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def validate(text) -> str:
    if text is None or not isinstance(text, str):
        raise InputError("Field 'text' must be a string.")
    text = normalise(text)
    if not text:
        raise InputError("Input text is empty. Please enter at least one English sentence.")
    if len(text) > MAX_CHARS:
        raise InputError(f"Input is too long ({len(text)} characters). The limit is {MAX_CHARS}.")
    if not re.search(r"[A-Za-z]", text):
        raise InputError("Input does not contain any English words.")
    return text


class GECPipeline:
    def __init__(self):
        self.annotator = errant.load("en")
        self.nlp = self.annotator.nlp
        # English word list shipped with ERRANT (used to tell non-words from real words)
        try:
            from errant.en import classifier as _cl
            self.vocab = set(w.lower() for w in _cl.spell)
        except Exception:
            self.vocab = set()

    # -------------------------------------------------------------- utilities
    def split_sentences(self, text: str) -> List[str]:
        sents = []
        for para in re.split(r"\n\s*\n|\n", text):
            para = para.strip()
            if not para:
                continue
            for s in self.nlp(para).sents:
                st = s.text.strip()
                if st:
                    sents.append(st)
        return sents

    def parse(self, s: str):
        return self.annotator.parse(s, tokenise=True)

    @staticmethod
    def apply_edits(doc, edits: List[Dict]) -> str:
        """Apply token-level edits {o_start,o_end,c_str} to `doc` and detokenise."""
        edits = sorted(edits, key=lambda e: (e["o_start"], e["o_end"]))
        out, i, k = [], 0, 0
        n = len(doc)
        while i <= n:
            # insertions before token i
            while k < len(edits) and edits[k]["o_start"] == i and edits[k]["o_end"] == i:
                if edits[k]["c_str"]:
                    out.append(edits[k]["c_str"] + " ")
                k += 1
            if i == n:
                break
            if k < len(edits) and edits[k]["o_start"] == i:
                e = edits[k]
                if e["c_str"]:
                    out.append(e["c_str"] + doc[e["o_end"] - 1].whitespace_)
                i = e["o_end"]
                k += 1
                continue
            out.append(doc[i].text_with_ws)
            i += 1
        text = "".join(out)
        text = re.sub(r"\s+([.,!?;:%)])", r"\1", text)
        text = re.sub(r"\(\s+", "(", text)
        text = re.sub(r"\s{2,}", " ", text).strip()
        if text and doc.text[:1].isupper():
            text = text[0].upper() + text[1:]
        return text

    @staticmethod
    def _overlaps(e: Dict, iss: RuleIssue) -> bool:
        a1, a2 = e["o_start"], max(e["o_end"], e["o_start"] + 1)
        b1, b2 = iss.start, max(iss.end, iss.start + 1)
        return a1 < b2 and b1 < a2

    @staticmethod
    def _edit_dict(e, source="model") -> Dict:
        return {"o_start": e.o_start, "o_end": e.o_end, "o_str": e.o_str,
                "c_str": e.c_str, "type": e.type, "source": source}

    def _is_risky(self, e: Dict, doc) -> bool:
        body = e["type"].split(":", 1)[-1]
        span = doc[e["o_start"]:e["o_end"]]
        if any(t.pos_ in ("PROPN", "NUM") for t in span):
            return True
        if body in CONTENT_TYPES:
            return True
        if len(e["o_str"].split()) + len(e["c_str"].split()) > 4 and body != "WO":
            return True
        return False

    # -------------------------------------------------------------- engines
    def _model_edits(self, doc, hyp: str) -> List[Dict]:
        if hyp.strip() == doc.text.strip():
            return []
        cor = self.parse(hyp)
        return [self._edit_dict(e) for e in self.annotator.annotate(doc, cor)
                if e.type not in ("UNK", "noop")]

    def _edit_class(self, e: Dict, doc) -> str:
        """mechanical | grammatical | deletion | content (risky)"""
        body = e["type"].split(":", 1)[-1]
        if body == "ORTH" and e["o_str"].lower() == e["c_str"].lower():
            return "mechanical"                                   # capitalisation only
        if body == "SPELL" and e["o_str"].lower() not in self.vocab:
            return "mechanical"                                   # non-word -> real word
        if self._is_risky(e, doc):
            return "content"
        if e["type"].startswith("U:"):
            return "deletion"
        return "grammatical"

    def _guard(self, doc, model_edits: List[Dict], issues: List[RuleIssue], trace: list) -> List[Dict]:
        """Over-correction guard.

        Every model edit is scored IN CONTEXT with a leave-one-out language-model test:
            gain(e) = logP_GPT2(all edits)  -  logP_GPT2(all edits except e)
        i.e. how much worse the corrected sentence becomes if this edit is undone.
        The edit is kept if it is licensed by a rule detection, is purely mechanical
        (capitalisation, non-word spelling), or its gain exceeds a margin that grows
        with the risk of changing the meaning (content words, names, numbers).
        """
        if not model_edits:
            return []
        lm = models.get("lm")
        full = lm.score(self.apply_edits(doc, model_edits))
        margins = {"mechanical": None, "grammatical": MARGIN, "deletion": MARGIN_DELETE, "content": MARGIN_RISKY}
        accepted = []
        for e in model_edits:
            licensed = any(self._overlaps(e, iss) for iss in issues)
            cls = self._edit_class(e, doc)
            if licensed or cls == "mechanical":
                e["guard"] = "licensed-by-rule" if licensed else "mechanical"
                accepted.append(e)
                trace.append({"edit": f"{e['o_str']} -> {e['c_str']}", "type": e["type"], "class": cls,
                              "decision": "accept", "reason": e["guard"]})
                continue
            others = [x for x in model_edits if x is not e]
            gain = full - lm.score(self.apply_edits(doc, others))
            ok = gain >= margins[cls]
            trace.append({"edit": f"{e['o_str']} -> {e['c_str']}", "type": e["type"], "class": cls,
                          "lm_gain": round(gain, 2), "margin": margins[cls], "decision": "accept" if ok else "reject"})
            if ok:
                e["guard"] = f"lm-gain {gain:.1f}"
                accepted.append(e)
        return accepted

    def _rule_ok(self, doc, iss: RuleIssue, accepted: List[Dict]) -> bool:
        """Rule fallback is accepted when the LM does not prefer the original."""
        lm = models.get("lm")
        e = {"o_start": iss.start, "o_end": iss.end, "c_str": iss.replacement}
        return lm.score(self.apply_edits(doc, accepted + [e])) - lm.score(self.apply_edits(doc, accepted)) >= RULE_MARGIN

    def correct_sentence(self, s: str, engine: str = "hybrid", hyp: Optional[str] = None) -> Dict:
        doc = self.parse(s)
        issues = detect(doc)
        trace: list = []
        accepted: List[Dict] = []

        if engine == "languagetool":
            final = models.get("lt").correct(s)
        elif engine == "rules":
            accepted = [{"o_start": i.start, "o_end": i.end, "c_str": i.replacement, "source": "rule"} for i in issues]
            final = self.apply_edits(doc, accepted)
        else:
            if hyp is None:
                hyp = models.get("t5").correct(s)
            if engine == "t5":
                final = hyp
            else:
                medits = self._model_edits(doc, hyp)
                if engine == "hybrid":
                    accepted = self._guard(doc, medits, issues, trace)
                else:
                    accepted = list(medits)
                # rule fallback for errors the model missed
                for iss in issues:
                    if iss.confidence >= 0.8 and not any(self._overlaps(e, iss) for e in accepted) \
                            and (engine != "hybrid" or self._rule_ok(doc, iss, accepted)):
                        accepted.append({"o_start": iss.start, "o_end": iss.end, "c_str": iss.replacement, "source": "rule"})
                        trace.append({"edit": f"{doc[iss.start:iss.end].text} -> {iss.replacement}", "type": iss.rule_id,
                                      "decision": "accept", "reason": "rule fallback (model missed it)"})
                # remove overlapping edits (keep first)
                accepted.sort(key=lambda e: (e["o_start"], e["o_end"]))
                clean, last = [], -1
                for e in accepted:
                    if e["o_start"] >= last or e["o_start"] == e["o_end"] == last:
                        clean.append(e)
                        last = max(e["o_end"], last)
                final = self.apply_edits(doc, clean)
        return self._describe(doc, s, final, issues, engine, trace, hyp)

    # -------------------------------------------------------------- output
    def _describe(self, doc, s, final, issues, engine, trace, hyp) -> Dict:
        final = final.strip() or s
        changed = final != s
        errors = []
        if changed:
            cor = self.parse(final)
            for e in self.annotator.annotate(doc, cor):
                rule = next((i for i in issues if self._overlaps(
                    {"o_start": e.o_start, "o_end": e.o_end}, i)), None)
                op = e.type.split(":")[0]
                cat = rule.category if rule else errant_to_category(e.type)
                o_cs = doc[e.o_start].idx if e.o_start < len(doc) else len(doc.text)
                o_ce = (doc[e.o_end - 1].idx + len(doc[e.o_end - 1].text)) if e.o_end > e.o_start else o_cs
                c_cs = cor[e.c_start].idx if e.c_start < len(cor) else len(cor.text)
                c_ce = (cor[e.c_end - 1].idx + len(cor[e.c_end - 1].text)) if e.c_end > e.c_start else c_cs
                errors.append({
                    "category": cat, "errant_type": e.type, "operation": {"M": "missing", "U": "unnecessary", "R": "replace"}.get(op, op),
                    "original_text": e.o_str, "corrected_text": e.c_str,
                    "original_offsets": [o_cs, o_ce], "corrected_offsets": [c_cs, c_ce],
                    "explanation": (rule.explanation or explain(cat, op, e.o_str, e.c_str)) if rule else explain(cat, op, e.o_str, e.c_str),
                    "source": ("rule + model" if rule and engine.startswith("hybrid") else "rule") if rule else
                              ("languagetool" if engine == "languagetool" else "model"),
                })
        cats = []
        for er in errors:
            if er["category"] not in cats:
                cats.append(er["category"])
        detected_only = [i.to_dict() for i in issues] if not changed else []
        return {
            "original": s,
            "corrected": final,
            "has_error": changed,
            "error_category": ", ".join(cats) if cats else "No error",
            "categories": cats,
            "errors": errors,
            "explanation": " ".join(e["explanation"] for e in errors) if errors else
                           "No grammatical error detected - the sentence was left unchanged.",
            "rule_detections": [i.to_dict() for i in issues],
            "model_raw_output": hyp,
            "guard_trace": trace,
            "unresolved_detections": detected_only,
        }

    def run(self, text: str, engine: str = "hybrid") -> Dict:
        if engine not in ENGINES:
            raise InputError(f"Unknown engine '{engine}'. Choose one of: {', '.join(ENGINES)}.")
        t0 = time.time()
        text = validate(text)
        sents = self.split_sentences(text)
        hyps = [None] * len(sents)
        if engine in ("t5", "hybrid", "hybrid_noguard"):
            hyps = models.get("t5").correct_batch(sents)
        results = [self.correct_sentence(s, engine, h) for s, h in zip(sents, hyps)]
        n_err = sum(r["has_error"] for r in results)
        return {
            "engine": engine,
            "num_sentences": len(results),
            "num_sentences_with_errors": n_err,
            "corrected_text": " ".join(r["corrected"] for r in results),
            "processing_ms": int((time.time() - t0) * 1000),
            "results": results,
        }
