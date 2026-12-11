# -*- coding: utf-8 -*-
"""
MEMBRE 3 : modèles de langue (vraisemblance de la requête) sur MEDLINE.

Tous les modèles partent de l'index commun (preprocessing_indexing.load_index()).
Chaque fonction renvoie, pour une requête, la liste classée [(doc_id, score), ...]
sur les 1033 documents (ordre décroissant du score), comme bir_bm25.py.

SOURCES : cours « Chapitre 9 : Modèle de langue pour la RI » (Dr I. Bida), Lab 4, Lab 5.

PRINCIPE (cours, III.3 : génération de la requête par le document)
    RSV(Q, d) = P(Q | M_d) = produit sur les termes t de Q de P(t | M_d)   (unigramme)
    Calculé en log-domaine (Lab 5) pour éviter le sous-dépassement :
        score(Q, d) = somme sur t de Q de ln P(t | d)

NOTATIONS
    tf    = freq(t, d), fréquence brute du terme t dans le document d      (matrice TF)
    |d|   = dl[d], nombre de mots du document     avdl = N_avg, longueur moyenne (~93,1)
    |C|   = somme des |d| (nombre de mots de la collection, 96 191)
    P(t|C) = freq(t dans la collection) / |C|     (cours, diapo 27)

LES 4 MODELES
    1. MLE (diapos 12, 36)
           P(t|d) = tf / |d|
    2. Add-1 / Laplace (diapo 16)
           P(t|d) = (tf + 1) / (|d| + |V|)          [voir ADD1_VOCAB pour |V|]
    3. Jelinek-Mercer (diapo 25, exemple corrigé diapo 41)
           P(t|d) = lam * tf/|d| + (1 - lam) * P(t|C)       lam = 0,2 (Lab 5)
           lam pondère le DOCUMENT, (1 - lam) la collection.
    4. Dirichlet (diapos 26-27, exemple corrigé diapo 43)
           P(t|d) = (tf + mu * P(t|C)) / (|d| + mu)
           mu = 0,3 * N_avg   (Lab 4, p. 2 : « mu ~ 0.3 x N_avg »), soit ~ 27,9.

DEUX POINTS QUE LES DOCUMENTS NE TRANCHENT PAS -> deux interrupteurs (à confirmer)
    MLE_ZERO_RANKING
      "tie"           (défaut, lettre du cours) : un document auquel il manque ne serait-ce
                      qu'un terme a RSV = 0 (diapo 40, d2 : RSV = 0). Tous ces documents sont
                      ex-aequo (ordre par identifiant). Sur MEDLINE : 27 requêtes sur 30 n'ont
                      AUCUN document avec tous les termes -> le MLE est presque inutilisable
                      (MAP ~ 0,06). C'est précisément ce que le lissage corrige.
      "missing_terms" : extension hors cours : à RSV = 0, on classe quand même par nombre de
                      termes manquants croissant, puis par vraisemblance (MAP ~ 0,47).
    ADD1_VOCAB
      "collection"    (défaut) : |V| = taille du vocabulaire de la collection (9 996), lecture de la
                      diapo 16 (« V = ensemble de tous les n-grammes possibles »). Seule lecture
                      qui donne une vraie distribution de probabilité (somme = 1 sur le vocabulaire,
                      exigée par les diapos 7 et 14).
      "document"      : |V| = nombre de termes distincts du document. C'est le calcul de l'exercice
                      corrigé, diapo 21 (N = 25 + 7 = 32), reproduit exactement par ce mode.
                      Sur MEDLINE il dégrade fortement Add-1 (MAP ~ 0,05) : un document court a un
                      dénominateur plus petit et passe devant, qu'il corresponde ou non à la requête.

AUTRES CHOIX D'IMPLEMENTATION
    - Termes de la requête absents du vocabulaire de la collection : ignorés (comme dans les
      autres modèles). Ils annuleraient P(Q|d) pour TOUS les documents sans les départager.
    - Termes répétés dans la requête : comptés avec leur multiplicité (produit sur Q).
    - ln(0) est remplacé par LOG_ZERO = -1000 pour garder des scores finis (le CSV en a besoin).
    - Ex-aequo : par identifiant de document croissant (même règle que bir_bm25.py).
    - Logarithme népérien ; la base ne change pas le classement.
"""
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

from preprocessing_indexing import OUT, load_index

# ---------------------------------------------------------------- paramètres
LAMBDA_JM = 0.2                  # Jelinek-Mercer, Lab 5 (poids du DOCUMENT)
MU_FACTOR = 0.3                  # Dirichlet, Lab 4 : mu = 0.3 * N_avg
MLE_ZERO_RANKING = "tie"         # "tie" | "missing_terms"   (voir l'en-tête)
ADD1_VOCAB = "collection"        # "collection" | "document" (voir l'en-tête)
LOG_ZERO = -1000.0               # remplace ln(0)


# ----------------------------------------------------------------- utilitaires
def _rank(idx, scores):
    """scores (vecteur sur les docs) -> [(doc_id, score)] trié décroissant (ex-aequo : id croissant)."""
    docs = np.asarray(idx["docs"])
    order = np.lexsort((docs, -scores))
    return [(int(docs[i]), float(scores[i])) for i in order]


def _query_likelihood(idx, qid, prob, zero_docs_tie=False):
    """Moteur commun aux 4 modèles.

    prob(tf, dl, pc) renvoie la matrice P(t|d) de taille (nb termes requête x N) ;
    seule cette formule change d'un modèle à l'autre.
        tf : fréquences brutes des termes de la requête dans chaque document  (m x N)
        dl : longueurs des documents                                          (1 x N)
        pc : P(t|C) des termes de la requête                                  (m x 1)
    zero_docs_tie : si True, tout document avec P(t|d) = 0 pour un terme a RSV = 0,
        donc le même score (LOG_ZERO) : ex-aequo, comme dans le cours.
    """
    # termes de la requête présents dans l'index, avec leur multiplicité
    qtf = Counter(t for t in idx["queries"][qid]["terms"] if t in idx["pos"])
    if not qtf:
        return _rank(idx, np.zeros(idx["N"]))

    rows = [idx["pos"][t] for t in qtf]
    w = np.array(list(qtf.values()), dtype=float)          # multiplicité de chaque terme

    tf = idx["TF"][rows, :].toarray()                      # (m x N)
    dl = np.asarray(idx["dl"], dtype=float)[None, :]       # (1 x N)
    C = float(np.sum(idx["dl"]))                           # |C|
    pc = (tf.sum(axis=1) / C)[:, None]                     # P(t|C)   (m x 1)

    P = prob(tf, dl, pc)                                   # P(t|d)   (m x N)

    # log-domaine : ln P, avec LOG_ZERO là où P = 0 (seul le MLE en produit)
    logP = np.full(P.shape, LOG_ZERO)
    np.log(P, out=logP, where=P > 0)
    score = w @ logP                                       # somme_t ln P(t|d)

    if zero_docs_tie:                                      # RSV = 0 : tous ex-aequo
        score = np.where((P > 0).all(axis=0), score, LOG_ZERO)

    return _rank(idx, score)


# ----------------------------------------------------------------- les modèles
def lm_mle(idx, qid, zero_ranking=None):
    """Maximum de vraisemblance : P(t|d) = tf / |d|."""
    zero_ranking = zero_ranking or MLE_ZERO_RANKING
    return _query_likelihood(idx, qid, lambda tf, dl, pc: tf / dl,
                             zero_docs_tie=(zero_ranking == "tie"))


def lm_laplace(idx, qid, vocab=None):
    """Add-1 (Laplace) : P(t|d) = (tf + 1) / (|d| + |V|)."""
    vocab = vocab or ADD1_VOCAB
    if vocab == "collection":                              # |V| = vocabulaire de la collection
        V = float(len(idx["terms"]))
    else:                                                  # "document" : termes distincts du doc
        V = idx["TF"].getnnz(axis=0).astype(float)[None, :]
    return _query_likelihood(idx, qid, lambda tf, dl, pc: (tf + 1.0) / (dl + V))


def lm_jelinek_mercer(idx, qid, lam=LAMBDA_JM):
    """Jelinek-Mercer : P(t|d) = lam * tf/|d| + (1 - lam) * P(t|C)."""
    return _query_likelihood(
        idx, qid, lambda tf, dl, pc: lam * tf / dl + (1.0 - lam) * pc)


def lm_dirichlet(idx, qid, mu=None):
    """Dirichlet : P(t|d) = (tf + mu * P(t|C)) / (|d| + mu), mu = 0,3 * N_avg par défaut."""
    mu = MU_FACTOR * idx["avdl"] if mu is None else mu
    return _query_likelihood(
        idx, qid, lambda tf, dl, pc: (tf + mu * pc) / (dl + mu))


# ------------------------------------------------------------------ intégration
def run_all(idx=None, qids=None):
    """Lance les 4 modèles du Membre 3 sur toutes les requêtes.
    Renvoie {nom_modèle: {qid: classement}} (même structure que bir_bm25.run_all).
    Les noms contiennent MLE / Add-1 / Jelinek / Dirichlet, mots reconnus par txt_to_csv.py."""
    idx = idx or load_index()
    qids = qids or sorted(idx["queries"])
    mu = MU_FACTOR * idx["avdl"]
    models = {
        "LM MLE (maximum likelihood estimation)":
            lambda q: lm_mle(idx, q),
        "LM Add-1 (Laplace smoothing)":
            lambda q: lm_laplace(idx, q),
        f"LM Jelinek-Mercer (lambda={LAMBDA_JM})":
            lambda q: lm_jelinek_mercer(idx, q),
        f"LM Dirichlet (mu={mu:.2f})":
            lambda q: lm_dirichlet(idx, q),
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


# ------------------------------------------------------------------ sauvegarde
def _slug(name):
    """'LM Dirichlet (mu=27.94)' -> 'LM_Dirichlet_mu_27_94'"""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


def save_results(idx, name, runs):
    """Écrit output/<modèle>_results.txt, même format que LSI_results.txt / BM25 :
    à copier ensuite dans raw_results/ pour txt_to_csv.py."""
    lines = [
        f"{name}",
        f"Documents : {idx['N']}",
        "Score = log-vraisemblance de la requête ln P(q|d) (log-domaine).",
        f"MLE : RSV = 0 (ln = -inf) est écrit {LOG_ZERO:.0f} ; Add-1 : |V| = {ADD1_VOCAB}.",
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
    print(f"{'Modèle':42s}  MAP    P@10")
    for name, runs in res.items():
        aps, p10 = [], []
        for q, ranking in runs.items():
            rel = idx["qrels"].get(q, [])
            if not rel:
                continue
            aps.append(_average_precision(ranking, rel))
            p10.append(sum(d in set(rel) for d, _ in ranking[:10]) / 10)
        print(f"{name:42s}  {np.mean(aps):.4f}  {np.mean(p10):.4f}")
        save_results(idx, name, runs)
    q1 = idx["queries"][1]
    print("\nRequête 1 :", q1["text"][:90], "...")
    print("Top 5 Dirichlet :", lm_dirichlet(idx, 1)[:5])
