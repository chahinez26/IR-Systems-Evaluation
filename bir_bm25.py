# -*- coding: utf-8 -*-
"""
MEMBRE 2 : modèles BIR (classique / étendu, avec ou sans pertinence) et BM25.

Tous les modèles partent de l'index commun (preprocessing_indexing.load_index()).
Chaque fonction renvoie, pour une requête, la liste classée [(doc_id, score), ...]
sur les 1033 documents (ordre décroissant du score).

Modèles :
  1. bir_classic(idx, qid, use_relevance=False)   BIR classique
  2. bir_extended(idx, qid, use_relevance=False)  BIR étendu (pondération tf)
  3. bm25(idx, qid, k1=1.2, b=0.75)               BM25
  + run_all(idx) -> {nom_modèle: {qid: classement}} pour l'intégration (Membres 4 et 6)
"""
import re
import unicodedata
from pathlib import Path
import numpy as np
from preprocessing_indexing import OUT, load_index

# ----------------------------------------------------------------- utilitaires
def _query_terms(idx, qid):
    """Termes de la requête présents dans l'index, avec leur fréquence dans la requête."""
    qtf = {}
    for t in idx["queries"][qid]["terms"]:
        if t in idx["pos"]:                      # terme absent de l'index : ignoré
            qtf[t] = qtf.get(t, 0) + 1
    return qtf

def _rank(idx, scores):
    """scores (vecteur sur les docs) -> [(doc_id, score)] trié décroissant (ex-aequo : id croissant)."""
    docs = np.asarray(idx["docs"])
    order = np.lexsort((docs, -scores))
    return [(int(docs[i]), float(scores[i])) for i in order]

def _presence(idx, rows):
    """Matrice binaire (|rows| x N) : le terme apparaît-il dans le document ?"""
    return (idx["TF"][rows, :].toarray() > 0).astype(float)

# ------------------------------------------------------------- BIR classique
def _bir_weights(idx, rows, qid, use_relevance):
    """Poids c_t de chaque terme de la requête.
    Sans pertinence (formule lissée du cours) : c_t = log10((N - n_t + 0.5) / (n_t + 0.5))
    Avec pertinence (R docs pertinents, r_t contenant t), formule lissée du cours :
        c_t = log10( [(r_t + 0.5) / (R - r_t + 0.5)] / [(n_t - r_t + 0.5) / (N - n_t - R + r_t + 0.5)] )
    """
    N = idx["N"]
    n = idx["n_i"][rows].astype(float)
    if not use_relevance:
        return np.log10((N - n + 0.5) / (n + 0.5)), None
    rel = [d for d in idx["qrels"].get(qid, []) if d in set(idx["docs"])]
    R = len(rel)
    cols = [idx["docs"].index(d) for d in rel]
    P = _presence(idx, rows)
    r = P[:, cols].sum(axis=1) if R else np.zeros(len(rows))
    num = (r + 0.5) / (R - r + 0.5)
    den = (n - r + 0.5) / (N - n - R + r + 0.5)
    return np.log10(num / den), R

def bir_classic(idx, qid, use_relevance=False):
    """RSV(q,d) = somme sur t dans q∩d de c_t   (document et requête binaires)."""
    qtf = _query_terms(idx, qid)
    if not qtf:
        return _rank(idx, np.zeros(idx["N"]))
    rows = [idx["pos"][t] for t in qtf]
    c, _ = _bir_weights(idx, rows, qid, use_relevance)
    P = _presence(idx, rows)
    return _rank(idx, c @ P)

# ---------------------------------------------------------------- BIR étendu
def bir_extended(idx, qid, use_relevance=False):
    """BIR étendu / pondéré (cours ch. 6 + Lab 3) :
        RSV(q,dj) = somme sur t dans q∩dj de  w_tj * qtf_t * c_t
    - w_tj : poids TF-IDF du terme dans le document (matrice TF_IDF de l'index commun)
    - qtf_t : poids du terme dans la requête = 1 (vecteur binaire, comme demandé au Lab 3)
    - c_t : même poids probabiliste que le BIR classique (avec ou sans pertinence)."""
    qtf = _query_terms(idx, qid)
    if not qtf:
        return _rank(idx, np.zeros(idx["N"]))
    rows = [idx["pos"][t] for t in qtf]
    c, _ = _bir_weights(idx, rows, qid, use_relevance)
    Wd = idx["TF_IDF"][rows, :].toarray()            # w_tj (0 si le terme est absent du doc)
    return _rank(idx, c @ Wd)                         # qtf = 1 pour chaque terme

# ---------------------------------------------------------------------- BM25
def bm25(idx, qid, k1=1.2, b=0.75):
    """BM25 :
        RSV(q,d) = somme_t  idf_t * ((k1+1) tf) / (k1 ((1-b) + b dl/avdl) + tf)
        idf_t = log10((N - n_t + 0.5)/(n_t + 0.5))   (même idf que le BIR sans pertinence)
    Les termes de la requête répétés comptent une seule fois."""
    qtf = _query_terms(idx, qid)
    if not qtf:
        return _rank(idx, np.zeros(idx["N"]))
    rows = [idx["pos"][t] for t in qtf]
    N = idx["N"]
    n = idx["n_i"][rows].astype(float)
    idf = np.log10((N - n + 0.5) / (n + 0.5))
    TF = idx["TF"][rows, :].toarray()
    K = k1 * ((1 - b) + b * idx["dl"] / idx["avdl"])      # longueur de normalisation par doc
    S = ((k1 + 1) * TF) / (K[None, :] + TF)
    return _rank(idx, idf @ S)

# ------------------------------------------------------------------ intégration
def run_all(idx=None, qids=None):
    """Lance les 5 modèles du Membre 2 sur toutes les requêtes."""
    idx = idx or load_index()
    qids = qids or sorted(idx["queries"])
    models = {
        "BIR classique (sans pertinence)": lambda q: bir_classic(idx, q, False),
        "BIR classique (avec pertinence)": lambda q: bir_classic(idx, q, True),
        "BIR étendu (sans pertinence)":    lambda q: bir_extended(idx, q, False),
        "BIR étendu (avec pertinence)":    lambda q: bir_extended(idx, q, True),
        "BM25 (k1=1.2, b=0.75)":           lambda q: bm25(idx, q),
    }
    return {name: {q: f(q) for q in qids} for name, f in models.items()}

# ------------------------------------------------------- vérification rapide (MAP)
def _average_precision(ranking, relevant):
    rel, hits, ap = set(relevant), 0, 0.0
    for i, (d, _) in enumerate(ranking, 1):
        if d in rel:
            hits += 1
            ap += hits / i
    return ap / len(rel) if rel else 0.0

# ------------------------------------------------------------ sauvegarde
def _slug(name):
    """'BIR étendu (avec pertinence)' -> 'BIR_etendu_avec_pertinence'"""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")

def save_results(idx, name, runs):
    """Écrit output/<modèle>_results.txt, même format que LSI_results.txt."""
    lines = [
        f"{name}",
        f"Documents : {idx['N']}",
        "Requêtes binaires après le prétraitement commun (LAB 3).",
        "",
    ]
    for qid in sorted(runs):
        query = idx["queries"][qid]
        terms = query["terms"]
        present = sorted(set(terms) & idx["pos"].keys())
        absent = sorted(set(terms) - idx["pos"].keys())
        lines.extend([
            f"Q{qid} : {query['text']}",
            f"Termes indexés : {', '.join(present) or '(aucun)'}",
            f"Termes absents : {', '.join(absent) or '(aucun)'}",
            "Rang\tDocument\tRSV",
        ])
        lines.extend(
            f"{rank}\tD{doc_id}\t{score:.8f}"
            for rank, (doc_id, score) in enumerate(runs[qid], 1)
        )
        lines.append("")
    output = Path(OUT) / f"{_slug(name)}_results.txt"
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Résultats écrits dans : {output}")


if __name__ == "__main__":
    idx = load_index()
    res = run_all(idx)
    print(f"{'Modèle':36s}  MAP    P@10")
    for name, runs in res.items():
        aps, p10 = [], []
        for q, ranking in runs.items():
            rel = idx["qrels"].get(q, [])
            if not rel:
                continue
            aps.append(_average_precision(ranking, rel))
            p10.append(sum(d in set(rel) for d, _ in ranking[:10]) / 10)
        print(f"{name:36s}  {np.mean(aps):.4f}  {np.mean(p10):.4f}")
        save_results(idx, name, runs)
    q1 = idx["queries"][1]
    print("\nRequête 1 :", q1["text"][:90], "...")
    print("Top 5 BM25 :", bm25(idx, 1)[:5])