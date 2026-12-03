# -*- coding: utf-8 -*-
"""
PRÉTRAITEMENT ET INDEXATION de MEDLINE (Membre 1)


Entrées  (dossier data/) : med.tar.gz (extrait automatiquement) ou MED.ALL, MED.QRY, MED.REL
Sorties  (dossier output/) :
  - DocTermWeight_Porter.txt     <doc> <terme> <freq> <poids>   (même format que LAB 1)
  - InvertedIndexWeight_Porter.txt  <terme> <doc> <freq> <poids> (même format que LAB 1)
  - queries_preprocessed.json    {qid: {"text":..., "terms":[...]}}
  - qrels.json                   {qid: [doc_ids pertinents]}
  - TF.npz                       fréquences brutes freq(t,d)   (matrice creuse termes x docs)
  - TF_normalized.npz            TF = freq/max_freq(d)         (TF de la formule du cours)
  - TF_IDF.npz                   poids TF-IDF                  (matrice creuse termes x docs)
  - stats_arrays.npz             n_i, dl, idf
  - vocab.json                   liste des termes, liste des docs
  - stats.json                   N, |V|, avdl, |C| ...

Utilisation par les autres membres :
    from preprocessing_indexing import load_index, preprocess
    idx = load_index()           # F, W (scipy.sparse), docs, terms, dl, n_i ...

Lancer :  python preprocessing_indexing.py
"""
import os
import re
import json
import tarfile
import math
from collections import Counter, defaultdict

import numpy as np
import scipy.sparse as sp

import nltk
from nltk.tokenize import RegexpTokenizer
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# ---------------------------------------------------------------------
# CHEMINS (relatifs au script -> fonctionne sur tous les PC du groupe)
# ---------------------------------------------------------------------
BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "output")

# ---------------------------------------------------------------------
# PRÉTRAITEMENT (copie exacte des LAB 1-4)
# ---------------------------------------------------------------------
try:
    STOP = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords")
    STOP = set(stopwords.words("english"))

tokenizer = RegexpTokenizer(
    r'(?:[A-Za-z]\.)+'                  # abréviations (D.Z.A)
    r'|[A-Za-z]+[\-@]\d+(?:\.\d+)?'     # mots + chiffres (data-1)
    r'|\d+(?:[\.\,\-]\d+)*%?'           # nombres, décimaux, %
    r'|[A-Za-z]+'                       # mots simples
)
porter = PorterStemmer()


def preprocess(text):
    """texte -> liste de termes (avec répétitions)."""
    tokens = [t for t in tokenizer.tokenize(text.lower()) if t not in STOP]
    return [porter.stem(t) for t in tokens]


# ---------------------------------------------------------------------
# PRÉPARATION DES DONNÉES : extraction automatique de med.tar.gz
# ---------------------------------------------------------------------
NEEDED = ("MED.ALL", "MED.QRY", "MED.REL")


def ensure_data():
    """Si MED.ALL / MED.QRY / MED.REL ne sont pas dans data/, les extrait de
    data/med.tar.gz (l'archive téléchargée sur le site de Glasgow). 'r:*' détecte
    seul si l'archive est compressée ou non."""
    if all(os.path.exists(os.path.join(DATA, f)) for f in NEEDED):
        return
    archive = os.path.join(DATA, "med.tar.gz")
    if not os.path.exists(archive):
        raise FileNotFoundError(
            "Placez med.tar.gz (ou MED.ALL, MED.QRY, MED.REL) dans le dossier data/ : " + DATA)
    print("Extraction de", archive)
    with tarfile.open(archive, "r:*") as tar:
        for member in tar.getmembers():
            name = os.path.basename(member.name)       # ignore d'éventuels sous-dossiers
            if member.isfile() and name in NEEDED:
                with open(os.path.join(DATA, name), "wb") as out:
                    out.write(tar.extractfile(member).read())
    missing = [f for f in NEEDED if not os.path.exists(os.path.join(DATA, f))]
    if missing:
        raise FileNotFoundError("Fichiers absents de l'archive : " + ", ".join(missing))


# ---------------------------------------------------------------------
# LECTURE DES FICHIERS MEDLINE
# ---------------------------------------------------------------------
def read_med_file(path):
    """Lit MED.ALL ou MED.QRY (format .I id / .W texte). Renvoie {id(int): texte}."""
    items, cur_id, buf = {}, None, []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line.startswith(".I"):
                if cur_id is not None:
                    items[cur_id] = " ".join(buf).strip()
                cur_id, buf = int(line.split()[1]), []
            elif line.startswith(".W"):
                continue
            else:
                buf.append(line.strip())
    if cur_id is not None:
        items[cur_id] = " ".join(buf).strip()
    return items


def read_qrels(path):
    """MED.REL : '<qid> 0 <docid> 1'  ->  {qid: [docid, ...]} (identifiants en int)."""
    qrels = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) >= 4 and int(p[3]) > 0:
                qrels[int(p[0])].append(int(p[2]))
    return {q: sorted(set(d)) for q, d in sorted(qrels.items())}


# ---------------------------------------------------------------------
# CONSTRUCTION DE L'INDEX
# ---------------------------------------------------------------------
def build_index():
    os.makedirs(OUT, exist_ok=True)
    ensure_data()

    raw_docs = read_med_file(os.path.join(DATA, "MED.ALL"))
    raw_qrys = read_med_file(os.path.join(DATA, "MED.QRY"))
    qrels = read_qrels(os.path.join(DATA, "MED.REL"))

    doc_ids = sorted(raw_docs)                       # 1..1033 (ordre numérique)
    N = len(doc_ids)
    print(f"Documents : {N} | Requêtes : {len(raw_qrys)} | Requêtes avec qrels : {len(qrels)}")

    # 1-4. prétraitement des documents
    stems = {d: preprocess(raw_docs[d]) for d in doc_ids}
    freq = {d: Counter(stems[d]) for d in doc_ids}   # freq[d][t] = freq(t,d)

    # vocabulaire trié (même ordre que LAB 3 : sorted)
    terms = sorted({t for d in doc_ids for t in freq[d]})
    pos = {t: i for i, t in enumerate(terms)}
    V = len(terms)

    # matrice F (termes x documents), creuse
    rows, cols, vals = [], [], []
    for j, d in enumerate(doc_ids):
        for t, fr in freq[d].items():
            rows.append(pos[t]); cols.append(j); vals.append(fr)
    F = sp.csc_matrix((vals, (rows, cols)), shape=(V, N), dtype=np.float64)

    # n_i, dl, avdl, max_freq
    n_i = np.asarray((F > 0).sum(axis=1)).ravel()              # nb de docs contenant le terme
    dl = np.asarray(F.sum(axis=0)).ravel()                     # longueur de chaque doc
    max_freq = np.asarray(F.max(axis=0).todense()).ravel()
    avdl = float(dl.mean())

    # matrice W TF-IDF : w = freq/max_freq(d) * log10(1 + N/n_t)   (formule du TP)
    idf = np.log10(1 + N / n_i)
    Fc = F.tocoo()
    TFvals = Fc.data / max_freq[Fc.col]
    TFn = sp.csc_matrix((TFvals, (Fc.row, Fc.col)), shape=(V, N))
    Wvals = TFvals * idf[Fc.row]
    W = sp.csc_matrix((Wvals, (Fc.row, Fc.col)), shape=(V, N))

    # fichiers texte (format LAB 1) : DocTermWeight + InvertedIndexWeight
    with open(os.path.join(OUT, "DocTermWeight_Porter.txt"), "w", encoding="utf-8") as f:
        for d in doc_ids:
            for t in sorted(freq[d]):
                w = freq[d][t] / max(freq[d].values()) * idf[pos[t]]
                f.write(f"D{d} {t} {freq[d][t]} {w:.4f}\n")

    inverted = defaultdict(list)
    for d in doc_ids:
        for t in freq[d]:
            inverted[t].append(d)
    with open(os.path.join(OUT, "InvertedIndexWeight_Porter.txt"), "w", encoding="utf-8") as f:
        for t in sorted(inverted):
            for d in inverted[t]:
                w = freq[d][t] / max(freq[d].values()) * idf[pos[t]]
                f.write(f"{t} D{d} {freq[d][t]} {w:.4f}\n")

    # requêtes prétraitées (même pipeline)
    queries = {}
    for q in sorted(raw_qrys):
        queries[q] = {"text": raw_qrys[q], "terms": preprocess(raw_qrys[q])}
    with open(os.path.join(OUT, "queries_preprocessed.json"), "w", encoding="utf-8") as f:
        json.dump({str(q): v for q, v in queries.items()}, f, indent=1)

    with open(os.path.join(OUT, "qrels.json"), "w", encoding="utf-8") as f:
        json.dump({str(q): d for q, d in qrels.items()}, f)

    sp.save_npz(os.path.join(OUT, "TF.npz"), F)
    sp.save_npz(os.path.join(OUT, "TF_normalized.npz"), TFn)
    sp.save_npz(os.path.join(OUT, "TF_IDF.npz"), W)
    np.savez_compressed(os.path.join(OUT, "stats_arrays.npz"), n_i=n_i, dl=dl, idf=idf)
    with open(os.path.join(OUT, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump({"docs": doc_ids, "terms": terms}, f)
    stats = {"N": N, "V": V, "avdl": avdl, "collection_size": int(dl.sum()),
             "nb_queries": len(queries), "nb_qrels": sum(len(v) for v in qrels.values())}
    with open(os.path.join(OUT, "stats.json"), "w") as f:
        json.dump(stats, f, indent=1)

    print("Statistiques :", stats)
    print("Fichiers écrits dans :", OUT)


# ---------------------------------------------------------------------
# CHARGEMENT (pour les autres membres)
# ---------------------------------------------------------------------
def load_index():
    """Recharge l'index sans refaire le prétraitement.
    Retourne un dict : F=TF (freq brutes), TF_norm (freq/max_freq), W=TF_IDF (scipy.sparse csc, termes x docs), docs (ids int), terms,
    pos (terme->ligne), n_i, dl, avdl, idf, N, queries {qid:{text,terms}}, qrels {qid:[doc ids]}."""
    with open(os.path.join(OUT, "vocab.json"), encoding="utf-8") as f:
        v = json.load(f)
    arr = np.load(os.path.join(OUT, "stats_arrays.npz"))
    with open(os.path.join(OUT, "queries_preprocessed.json"), encoding="utf-8") as f:
        queries = {int(k): x for k, x in json.load(f).items()}
    with open(os.path.join(OUT, "qrels.json")) as f:
        qrels = {int(k): x for k, x in json.load(f).items()}
    F = sp.load_npz(os.path.join(OUT, "TF.npz"))
    TFn = sp.load_npz(os.path.join(OUT, "TF_normalized.npz"))
    W = sp.load_npz(os.path.join(OUT, "TF_IDF.npz"))
    dl = arr["dl"]
    return {"F": F, "TF": F, "TF_norm": TFn, "W": W, "TF_IDF": W, "docs": v["docs"], "terms": v["terms"],
            "pos": {t: i for i, t in enumerate(v["terms"])},
            "n_i": arr["n_i"], "dl": dl, "avdl": float(dl.mean()), "idf": arr["idf"],
            "N": len(v["docs"]), "queries": queries, "qrels": qrels}


if __name__ == "__main__":
    build_index()
