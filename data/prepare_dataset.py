"""
Task 1 - Dataset preparation and text preprocessing.

Dataset: Kaggle "Grammatical Error Correction Dataset" (pranav082001)
         files train_updated.csv / eval_updated.csv, columns (input, target).
         It is the JFLEG corpus (Napoles et al., 2017): every learner sentence
         appears 4 times, once per human reference correction.

Steps
  1. load + clean (drop empty / duplicate rows, strip whitespace)
  2. DETOKENISE (" ." -> ".", " n't" -> "n't" ...) so text looks like user input.
     NOTE: no lower-casing, stemming, lemmatisation, stop-word or punctuation
     removal - these would destroy tense, number, articles and word order,
     which is exactly the information grammar correction needs.
  3. group the 4 references of each source sentence
  4. sentence tokenisation (spaCy) - multi-sentence rows are flagged
  5. ERRANT alignment source vs. each reference -> typed edits -> categories
  6. statistics per category + stratified evaluation sample covering the
     7 assignment categories, plus clean control sentences

Run:  python data/prepare_dataset.py
Outputs (data/processed/):
  jfleg_<split>_clean.csv      one row per source sentence, refs joined by ' ||| '
  category_stats.csv           how often each error category occurs
  kaggle_eval_sample.csv       stratified sample used in evaluation (input, gold, category)
"""
import os
import re
import sys
from collections import Counter

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import errant                                   # noqa: E402
from gec.classify import errant_to_category, CORE_CATEGORIES   # noqa: E402

RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "processed")
SEP = " ||| "


def detokenise(t: str) -> str:
    t = str(t).strip()
    t = re.sub(r"\s+([.,!?;:%)\]}])", r"\1", t)
    t = re.sub(r"([(\[{$])\s+", r"\1", t)
    t = re.sub(r"\s+(n't|'s|'re|'ve|'ll|'d|'m)\b", r"\1", t)
    t = re.sub(r'"\s+(.*?)\s+"', r'"\1"', t)
    t = re.sub(r"\s{2,}", " ", t)
    return t


def load(split: str) -> pd.DataFrame:
    df = pd.read_csv(os.path.join(RAW, f"{split}_updated.csv"))
    df = df.dropna()
    df["input"] = df["input"].astype(str).map(detokenise)
    df["target"] = df["target"].astype(str).map(detokenise)
    df = df[(df["input"].str.len() > 0) & (df["target"].str.len() > 0)]
    return df


def main(sample_per_cat: int = 22, seed: int = 7):
    os.makedirs(OUT, exist_ok=True)
    ann = errant.load("en")
    nlp = ann.nlp
    stats_rows = []
    for split in ("train", "eval"):
        df = load(split)
        grouped = df.groupby("input", sort=False)["target"].apply(lambda s: list(dict.fromkeys(s))).reset_index()
        recs = []
        for _, r in grouped.iterrows():
            src = r["input"]
            src_doc = ann.parse(src, tokenise=True)
            n_sents = len(list(nlp(src).sents))
            best_ref, best_n, ref_cats = None, 1e9, Counter()
            for ref in r["target"]:
                edits = ann.annotate(src_doc, ann.parse(ref, tokenise=True))
                cats = [errant_to_category(e.type) for e in edits]
                ref_cats.update(set(cats))
                if len(edits) < best_n:          # minimal-edit reference
                    best_ref, best_n, best_cats = ref, len(edits), cats
            recs.append({
                "input": src, "references": SEP.join(r["target"]), "n_refs": len(r["target"]),
                "minimal_ref": best_ref, "minimal_ref_edits": best_n,
                "minimal_ref_categories": "; ".join(sorted(set(best_cats))),
                "n_sentences": n_sents, "n_tokens": len(src_doc),
                "is_correct_by_some_ref": any(t.strip() == src.strip() for t in r["target"]),
            })
            for c in set(best_cats):
                stats_rows.append({"split": split, "category": c})
        out = pd.DataFrame(recs)
        out.to_csv(os.path.join(OUT, f"jfleg_{split}_clean.csv"), index=False)
        print(f"{split}: {len(df)} pairs -> {len(out)} unique source sentences "
              f"(avg {out['n_tokens'].mean():.1f} tokens, {int((out['n_sentences'] > 1).sum())} multi-sentence rows)")

    st = pd.DataFrame(stats_rows).value_counts().rename("sentences").reset_index()
    st["core_category"] = st["category"].isin(CORE_CATEGORIES)
    st.sort_values(["split", "sentences"], ascending=[True, False]).to_csv(os.path.join(OUT, "category_stats.csv"), index=False)
    print(st[st.split == "eval"].sort_values("sentences", ascending=False).head(20).to_string(index=False))

    # ---- stratified samples from the held-out EVAL split -----------------------
    # DEV sample  (seed 7)  : used to tune the over-correction guard and rules
    # TEST sample (seed 99) : disjoint from DEV, used once for the final results
    ev = pd.read_csv(os.path.join(OUT, "jfleg_eval_clean.csv"))
    ev = ev[(ev["n_sentences"] == 1) & (ev["n_tokens"] <= 30) & (ev["minimal_ref_edits"] <= 4)]
    used = set()
    for name, sd in (("dev", seed), ("test", 99)):
        sample = stratified(ev, used, sample_per_cat, sd, name)
        sample.to_csv(os.path.join(OUT, f"kaggle_{name}_sample.csv"), index=False)
        print(f"{name} sample: {len(sample)} sentences")
        print(sample["category"].value_counts().to_string())


def stratified(ev, used, n, seed, name):
    chosen = []
    for cat in CORE_CATEGORIES:
        pool = ev[ev["minimal_ref_categories"].fillna("").str.contains(re.escape(cat)) & ~ev["input"].isin(used)]
        for _, r in pool.sample(min(n, len(pool)), random_state=seed).iterrows():
            used.add(r["input"])
            chosen.append({"id": f"{name[0].upper()}{len(chosen) + 1:03d}", "source": f"kaggle-jfleg-eval-{name}",
                           "category": cat, "input": r["input"], "gold": r["references"],
                           "all_categories": r["minimal_ref_categories"]})
    # "controls": at least one annotator left the sentence unchanged
    ctrl = ev[(ev["minimal_ref_edits"] == 0) & ~ev["input"].isin(used)]
    for _, r in ctrl.sample(min(15, len(ctrl)), random_state=seed).iterrows():
        used.add(r["input"])
        chosen.append({"id": f"{name[0].upper()}{len(chosen) + 1:03d}", "source": f"kaggle-jfleg-eval-{name}",
                       "category": "No error (control)", "input": r["input"], "gold": r["input"], "all_categories": ""})
    return pd.DataFrame(chosen)

if __name__ == "__main__":
    main()
