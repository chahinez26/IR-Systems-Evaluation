# -*- coding: utf-8 -*-
"""
MÉTRIQUES - PARTIE 2 (Lab 5, section 3)
    P@5, P@10, R-Precision, Reciprocal Rank, DCG@20, nDCG@20, Gain (%).

ranked   : liste des identifiants de documents, du 1er rang au dernier
relevant : ensemble des documents pertinents de la requête (MED.REL)
Pertinence binaire (rel_i = 0 ou 1).
"""
import numpy as np

from metrics_part1 import relevance_vector

# La formule du cours (ch. 7, V.4) est "log2_i" (valeur par défaut) :
#   "log2_i"        DCG@k = rel_1 + somme_{i=2..k} rel_i / log2(i)     (Järvelin & Kekäläinen)
#   "log2_i_plus_1" DCG@k = somme_{i=1..k} rel_i / log2(i + 1)         (trec_eval, scikit-learn)
DCG_FORMULAS = ("log2_i", "log2_i_plus_1")
DEFAULT_DCG = "log2_i"


def precision_at_k(ranked, relevant, k):
    """P@k = |pertinents dans les k premiers| / k."""
    return float(relevance_vector(ranked[:k], relevant).sum() / k)


def r_precision(ranked, relevant):
    """P@R avec R = nombre de documents pertinents de la requête."""
    return precision_at_k(ranked, relevant, len(relevant)) if relevant else 0.0


def reciprocal_rank(ranked, relevant):
    """1 / rang du premier document pertinent (0 si aucun). MRR = moyenne."""
    for i, d in enumerate(ranked, 1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def _dcg(rel, formula):
    if formula not in DCG_FORMULAS:
        raise ValueError(f"Formule DCG inconnue : {formula}")
    i = np.arange(1, len(rel) + 1)
    if formula == "log2_i":
        discount = np.log2(np.maximum(i, 2))        # rangs 1 et 2 : diviseur 1
    else:
        discount = np.log2(i + 1)
    return float((rel / discount).sum())


def dcg_at_k(ranked, relevant, k=20, formula=DEFAULT_DCG):
    return _dcg(relevance_vector(ranked[:k], relevant), formula)


def idcg_at_k(relevant, k=20, formula=DEFAULT_DCG):
    """DCG du classement idéal : min(k, |pertinents|) documents pertinents en tête."""
    return _dcg(np.ones(min(k, len(relevant))), formula)


def ndcg_at_k(ranked, relevant, k=20, formula=DEFAULT_DCG):
    ideal = idcg_at_k(relevant, k, formula)
    return dcg_at_k(ranked, relevant, k, formula) / ideal if ideal else 0.0


def gain_percent(new, baseline):
    """Gain (%) = (nouveau - référence) / référence * 100."""
    return (new - baseline) / baseline * 100 if baseline else float("nan")
