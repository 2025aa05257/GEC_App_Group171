"""
Experimental evaluation (Task 4).

Usage:
    python evaluation/evaluate.py                                   # test_sentences.csv, all engines
    python evaluation/evaluate.py --data data/kaggle_eval_sample.csv --tag kaggle

Metrics
  * ERRANT span-level correction  Precision / Recall / F0.5   (CoNLL-2014 / BEA-2019 standard)
  * ERRANT detection  P / R / F0.5 (edit span found, correction ignored)
  * GLEU  (Napoles et al., 2015/2016) - n-gram metric that rewards correct changes
           and penalises n-grams copied from the source that the reference changed
  * Exact-match accuracy (system output == gold sentence)
  * Sentence-level detection P / R / F0.5 (did the system change erroneous sentences?)
  * Over-correction rate = % of grammatically correct control sentences that were modified
  * Category accuracy = % of erroneous sentences whose gold category appears in the predicted categories
"""
import argparse
import json
import math
import os
import sys
import time
from collections import Counter

import shutil

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from gec import models                       # noqa: E402
from gec.pipeline import GECPipeline         # noqa: E402

ENGINE_ORDER = ["rules", "languagetool", "t5", "hybrid_noguard", "hybrid"]
ENGINE_NAMES = {
    "rules": "Rule-based (spaCy rules)",
    "languagetool": "LanguageTool",
    "t5": "T5 pretrained (raw)",
    "hybrid_noguard": "Hybrid, no guard",
    "hybrid": "Hybrid + over-correction guard",
}


def fbeta(p, r, b=0.5):
    return (1 + b * b) * p * r / (b * b * p + r) if (p + r) else 0.0


def ngrams(toks, n):
    return Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))


def gleu_corpus(sources, hyps, refs, max_n=4):
    """GLEU for GEC (Napoles et al. 2015, revised 2016), single reference."""
    stats = [0.0] * (2 * max_n)
    c_len = r_len = 0
    for s, h, r in zip(sources, hyps, refs):
        s, h, r = s.split(), h.split(), r.split()
        c_len += len(h)
        r_len += len(r)
        for n in range(1, max_n + 1):
            hn, rn, sn = ngrams(h, n), ngrams(r, n), ngrams(s, n)
            s_minus_r = sn - rn
            num = sum((hn & rn).values()) - sum((hn & s_minus_r).values())
            stats[2 * (n - 1)] += max(num, 0)
            stats[2 * (n - 1) + 1] += max(len(h) + 1 - n, 0)
    if any(stats[i] == 0 for i in range(0, 2 * max_n, 2)):
        # +1 smoothing (as in the reference implementation when a precision is zero)
        stats = [x + 1 for x in stats]
    log_p = sum(math.log(stats[2 * i] / stats[2 * i + 1]) for i in range(max_n)) / max_n
    bp = min(0.0, 1 - r_len / c_len) if c_len else 0.0
    return math.exp(bp + log_p)


def gleu_multi(sources, hyps, refs_list):
    """Multi-reference GLEU: mean over reference selections (Napoles et al. 2016)."""
    k = max(len(r) for r in refs_list)
    scores = [gleu_corpus(sources, hyps, [r[i % len(r)] for r in refs_list]) for i in range(k)]
    return sum(scores) / len(scores)


def edit_set(ann, orig_doc, text):
    cor = ann.parse(text, tokenise=True)
    return {(e.o_start, e.o_end, e.c_str.lower()) for e in ann.annotate(orig_doc, cor)
            if e.type not in ("noop", "UNK")}


def evaluate(df, engines, pipe, out_dir, tag):
    ann = pipe.annotator
    t5_cache = {}
    if any(e in engines for e in ("t5", "hybrid", "hybrid_noguard")):
        t0 = time.time()
        hyps = models.get("t5").correct_batch(df["input"].tolist())
        t5_cache = dict(zip(df["input"], hyps))
        print(f"T5 inference on {len(df)} sentences: {time.time() - t0:.1f}s")

    rows, summary = [], []
    for eng in engines:
        tp = fp = fn = 0
        dtp = dfp = dfn = 0
        s_tp = s_fp = s_fn = s_tn = 0
        exact = 0
        cat_hits = cat_total = 0
        hyps, all_refs = [], []
        t0 = time.time()
        for _, r in df.iterrows():
            src = r["input"]
            refs = [x.strip() for x in str(r["gold"]).split(" ||| ") if x.strip()]
            res = pipe.correct_sentence(src, eng, t5_cache.get(src))
            hyp = res["corrected"]
            hyps.append(hyp)
            odoc = ann.parse(src, tokenise=True)
            h = edit_set(ann, odoc, hyp)
            # multiple references: pick the one that gives the best F0.5 (ERRANT convention)
            best = None
            for ref in refs:
                g_ = edit_set(ann, odoc, ref)
                t_, p_, n_ = len(g_ & h), len(h - g_), len(g_ - h)
                pp = t_ / (t_ + p_) if t_ + p_ else 1.0
                rr = t_ / (t_ + n_) if t_ + n_ else 1.0
                key = (fbeta(pp, rr), t_, -p_, -n_)
                if best is None or key > best[0]:
                    best = (key, ref, g_)
            _, gold, g = best
            all_refs.append(refs)
            tp += len(g & h); fp += len(h - g); fn += len(g - h)
            gd, hd = {x[:2] for x in g}, {x[:2] for x in h}
            dtp += len(gd & hd); dfp += len(hd - gd); dfn += len(gd - hd)
            is_err = all(src.strip() != x for x in refs)
            changed = hyp.strip() != src.strip()
            if is_err and changed: s_tp += 1
            elif is_err: s_fn += 1
            elif changed: s_fp += 1
            else: s_tn += 1
            ok = hyp.strip() in refs
            exact += ok
            if is_err:
                gold_cats = [c.strip() for c in str(r["category"]).split(";")]
                cat_total += 1
                cat_hits += any(c in res["categories"] for c in gold_cats)
            rows.append({"engine": eng, "id": r.get("id", ""), "category": r["category"], "input": src,
                         "gold": gold, "output": hyp, "exact_match": ok, "changed": changed,
                         "predicted_categories": "; ".join(res["categories"]),
                         "guard_trace": json.dumps(res.get("guard_trace", []))})
        P = tp / (tp + fp) if tp + fp else 1.0
        R = tp / (tp + fn) if tp + fn else 0.0
        dP = dtp / (dtp + dfp) if dtp + dfp else 1.0
        dR = dtp / (dtp + dfn) if dtp + dfn else 0.0
        sP = s_tp / (s_tp + s_fp) if s_tp + s_fp else 1.0
        sR = s_tp / (s_tp + s_fn) if s_tp + s_fn else 0.0
        n_ctrl = s_fp + s_tn
        summary.append({
            "Engine": ENGINE_NAMES[eng], "engine_id": eng,
            "TP": tp, "FP": fp, "FN": fn,
            "Precision": round(P, 3), "Recall": round(R, 3), "F0.5": round(fbeta(P, R), 3),
            "Det_P": round(dP, 3), "Det_R": round(dR, 3), "Det_F0.5": round(fbeta(dP, dR), 3),
            "GLEU": round(gleu_multi(list(df["input"]), hyps, all_refs), 3),
            "Exact_match": round(exact / len(df), 3),
            "Sent_P": round(sP, 3), "Sent_R": round(sR, 3), "Sent_F0.5": round(fbeta(sP, sR), 3),
            "Controls": n_ctrl, "Controls_modified": s_fp,
            "Overcorrection_rate": round(s_fp / n_ctrl, 3) if n_ctrl else None,
            "Category_acc": round(cat_hits / cat_total, 3) if cat_total else None,
            "Seconds": round(time.time() - t0, 1),
        })
        print(f"{eng:15s} P={P:.3f} R={R:.3f} F0.5={fbeta(P, R):.3f} GLEU={summary[-1]['GLEU']:.3f} "
              f"EM={exact / len(df):.3f} overcorr={s_fp}/{n_ctrl}")
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(summary).to_csv(os.path.join(out_dir, f"metrics_{tag}.csv"), index=False)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"predictions_{tag}.csv"), index=False)
    return pd.DataFrame(summary), pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "evaluation", "test_sentences.csv"))
    ap.add_argument("--engines", default=",".join(ENGINE_ORDER))
    ap.add_argument("--tag", default="testset")
    ap.add_argument("--out", default=os.path.join(ROOT, "evaluation", "results"))
    a = ap.parse_args()
    data = pd.read_csv(a.data)
    engines = [e for e in a.engines.split(",") if e]
    if "languagetool" in engines and shutil.which("java") is None:
        print("WARNING: Java not found -> skipping the LanguageTool engine")
        engines.remove("languagetool")
    p = GECPipeline()
    print("device:", models.get_device())
    s, _ = evaluate(data, engines, p, a.out, a.tag)
    print(s.to_string(index=False))
