# -*- coding: utf-8 -*-
"""
Convert the .txt result files sent by team members into ONE csv PER MODEL:
    results/rankings/<model>.csv

Usage:
    1. put all the .txt files in a folder named  raw_results/
    2. python txt_to_csv.py

Expected txt structure (one block per query):
    <model title on the first line>
    Q1 : text of the query
    Rank   Document   RSV
    1      D13        6.44714275
    ...

Output columns: qid, rank, doc_id, score   (the model is given by the file name)
  - doc_id is an integer (the "D" prefix is removed)
  - model is renamed to the canonical names used by app.py
"""
import os
import re
import csv

RAW_DIR = "raw_results"
OUT_DIR = os.path.join("results", "rankings")
N_DOCS, N_QUERIES = 1033, 30


def canonical_name(title):
    """Map a free-text title (French or English) to the canonical model name."""
    t = title.lower()
    if "bir" in t:
        kind = "Extended" if ("tendu" in t or "extended" in t) else "Classic"
        learn = "NoLearning" if ("sans" in t or "without" in t or "no " in t) else "Learning"
        return f"BIR_{kind}_{learn}"
    if "vsm" in t or "vectoriel" in t or "cosin" in t:
        return "VSM"
    if "lsi" in t:
        return "LSI"
    if "bm25" in t:
        return "BM25"
    if "mle" in t or "maximum" in t:
        return "LM_MLE"
    if "laplace" in t or "add-1" in t:
        return "LM_Laplace"
    if "jelinek" in t:
        return "LM_JelinekMercer"
    if "dirichlet" in t:
        return "LM_Dirichlet"
    if "ltr" in t or "learning to rank" in t:
        return "LTR"
    return None


query_re = re.compile(r"^Q(\d+)\s*:")
row_re = re.compile(r"^(\d+)\s+D?(\d+)\s+(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*$")

rows = []
for fname in sorted(os.listdir(RAW_DIR)):
    if not fname.endswith(".txt"):
        continue
    path = os.path.join(RAW_DIR, fname)
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        lines = [l.rstrip("\n") for l in f]

    title = next((l.strip() for l in lines if l.strip()), fname)
    model = canonical_name(title)
    if model is None:
        print(f"[WARNING] {fname}: unknown model title '{title}' -> kept as is")
        model = title

    qid, count = None, 0
    for line in lines:
        m = query_re.match(line.strip())
        if m:
            qid = int(m.group(1))
            continue
        m = row_re.match(line.strip())
        if m and qid is not None:
            rows.append((model, qid, int(m.group(1)), int(m.group(2)), float(m.group(3))))
            count += 1
    print(f"{fname}: model = {model}, {count} rows")

# ---- checks ----
by_model = {}
for model, qid, rank, doc, score in rows:
    by_model.setdefault(model, {}).setdefault(qid, []).append(doc)
for model, qs in by_model.items():
    bad = [q for q, docs in qs.items() if len(docs) != N_DOCS or len(set(docs)) != N_DOCS]
    if len(qs) != N_QUERIES or bad:
        print(f"[CHECK] {model}: {len(qs)} queries found, problematic queries: {bad}")
    else:
        print(f"[OK] {model}: {N_QUERIES} queries x {N_DOCS} documents")

os.makedirs(OUT_DIR, exist_ok=True)
for model in by_model:
    out = os.path.join(OUT_DIR, f"{model}.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["qid", "rank", "doc_id", "score"])
        w.writerows((q, r, d, sc) for m, q, r, d, sc in rows if m == model)
    print(f"Written: {out}")