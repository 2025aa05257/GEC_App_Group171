"""
Over-correction analysis (Task 4D).

1. Clean-text stress test: 100 human-CORRECTED reference sentences from the JFLEG
   eval split are fed to every engine. Any modification of these already-correct
   sentences is an over-correction.
2. Guard sensitivity: the grammatical-edit margin of the hybrid guard is varied
   on the DEV sample to show the precision / recall / over-correction trade-off.

Run:  python evaluation/overcorrection_analysis.py
"""
import os
import sys

import shutil

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "evaluation"))
from gec import models, pipeline as pl          # noqa: E402
from evaluate import ENGINE_NAMES, edit_set, fbeta   # noqa: E402

OUT = os.path.join(ROOT, "evaluation", "results")
ENGINES = ["rules", "languagetool", "t5", "hybrid_noguard", "hybrid"]
if shutil.which("java") is None:
    print("WARNING: Java not found -> skipping the LanguageTool engine")
    ENGINES.remove("languagetool")


def clean_text_test(pipe, n=100, seed=3):
    ev = pd.read_csv(os.path.join(ROOT, "data", "processed", "jfleg_eval_clean.csv"))
    ev = ev[(ev["n_sentences"] == 1) & (ev["n_tokens"] <= 30)]
    refs = ev.sample(n, random_state=seed)["minimal_ref"].astype(str).tolist()
    refs = [r for r in refs if r.strip()]
    hyps = dict(zip(refs, models.get("t5").correct_batch(refs)))
    rows, details = [], []
    for eng in ENGINES:
        changed = 0
        for s in refs:
            out = pipe.correct_sentence(s, eng, hyps[s])["corrected"]
            if out.strip() != s.strip():
                changed += 1
                details.append({"engine": eng, "input": s, "output": out})
        rows.append({"Engine": ENGINE_NAMES[eng], "Clean sentences": len(refs), "Modified": changed,
                     "Over-correction rate": round(changed / len(refs), 3)})
        print(rows[-1])
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "overcorrection_clean_text.csv"), index=False)
    pd.DataFrame(details).to_csv(os.path.join(OUT, "overcorrection_clean_text_details.csv"), index=False)


def margin_sweep(pipe, margins=(-4.0, -2.0, 0.0, 1.0, 2.0, 4.0)):
    df = pd.read_csv(os.path.join(ROOT, "evaluation", "kaggle_dev_sample.csv"))
    ann = pipe.annotator
    hyps = dict(zip(df["input"], models.get("t5").correct_batch(df["input"].tolist())))
    rows = []
    for m in margins:
        pl.MARGIN = m
        tp = fp = fn = ctrl_mod = ctrl = 0
        for _, r in df.iterrows():
            src = r["input"]
            refs = [x.strip() for x in str(r["gold"]).split(" ||| ")]
            out = pipe.correct_sentence(src, "hybrid", hyps[src])["corrected"]
            od = ann.parse(src, tokenise=True)
            h = edit_set(ann, od, out)
            best = max(((len(edit_set(ann, od, g) & h), -len(h - edit_set(ann, od, g)), -len(edit_set(ann, od, g) - h))
                        for g in refs))
            tp += best[0]; fp += -best[1]; fn += -best[2]
            if r["category"].startswith("No error"):
                ctrl += 1
                ctrl_mod += out.strip() != src.strip()
        P = tp / (tp + fp) if tp + fp else 1.0
        R = tp / (tp + fn) if tp + fn else 0.0
        rows.append({"Grammatical-edit margin": m, "Precision": round(P, 3), "Recall": round(R, 3),
                     "F0.5": round(fbeta(P, R), 3), "Controls modified": f"{ctrl_mod}/{ctrl}"})
        print(rows[-1])
    pl.MARGIN = 0.0
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "guard_margin_sweep.csv"), index=False)


if __name__ == "__main__":
    p = pl.GECPipeline()
    clean_text_test(p)
    verified_clean_test(p)
    margin_sweep(p)


def verified_clean_test(pipe):
    """Over-correction on VERIFIED grammatical sentences: the gold corrections of the
    hand-built test set (checked manually by the team)."""
    df = pd.read_csv(os.path.join(ROOT, "evaluation", "test_sentences.csv"))
    sents = list(dict.fromkeys(df["gold"].astype(str).tolist()))
    hyps = dict(zip(sents, models.get("t5").correct_batch(sents)))
    rows, details = [], []
    for eng in ENGINES:
        changed = 0
        for s in sents:
            res = pipe.correct_sentence(s, eng, hyps[s])
            if res["corrected"].strip() != s.strip():
                changed += 1
                details.append({"engine": eng, "input": s, "output": res["corrected"],
                                "guard_trace": res.get("guard_trace")})
        rows.append({"Engine": ENGINE_NAMES[eng], "Clean sentences": len(sents), "Modified": changed,
                     "Over-correction rate": round(changed / len(sents), 3)})
        print(rows[-1])
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "overcorrection_verified_clean.csv"), index=False)
    pd.DataFrame(details).to_csv(os.path.join(OUT, "overcorrection_verified_clean_details.csv"), index=False)
