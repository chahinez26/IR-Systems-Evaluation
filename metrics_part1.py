# -*- coding: utf-8 -*-
"""
MÉTRIQUES - PARTIE 1 (Lab 5, section 3)
    Précision, Rappel, F1, courbe Précision-Rappel, courbe interpolée (11 points),
    MAP et MAP interpolée.

Convention commune à toutes les fonctions :
    ranked   : liste des identifiants de documents, du 1er rang au dernier
    relevant : ensemble des documents pertinents de la requête (MED.REL)
Pertinence binaire.
"""
import numpy as np

N_LEVELS = 11                                        # rappel 0.0, 0.1, ..., 1.0
RECALL_LEVELS = np.arange(N_LEVELS) / 10


def relevance_vector(ranked, relevant):
    """rel_i = 1 si le document au rang i est pertinent, 0 sinon."""
    return np.array([1 if d in relevant else 0 for d in ranked], dtype=int)


def precision_recall_f1(ranked, relevant, k):
    """Précision, rappel et F1 sur l'ensemble retrouvé = les k premiers documents.
        P = |pertinents retrouvés| / k
        R = |pertinents retrouvés| / |pertinents|
        F1 = 2PR / (P + R)        (0 si P + R = 0)
    """
    hits = int(relevance_vector(ranked[:k], relevant).sum())
    p = hits / k
    r = hits / len(relevant) if relevant else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1


def pr_curve(ranked, relevant):
    """Courbe Précision-Rappel : (précision, rappel) à chaque rang i = 1..n."""
    hits = np.cumsum(relevance_vector(ranked, relevant))
    precision = hits / np.arange(1, len(ranked) + 1)
    recall = hits / len(relevant) if relevant else np.zeros(len(ranked))
    return precision, recall


def interpolated_pr(ranked, relevant):
    """Précision interpolée aux 11 niveaux de rappel :
        P_interp(r_j) = max { P(i) : R(i) >= r_j }      (0 si r_j n'est jamais atteint)
    La comparaison R(i) >= j/10 est faite en entiers (10 * hits >= j * |pertinents|)
    pour éviter les erreurs d'arrondi (ex. 3/10 < 0.30000000000000004).
    """
    out = np.zeros(N_LEVELS)
    if not relevant:
        return out
    hits = np.cumsum(relevance_vector(ranked, relevant))
    precision = hits / np.arange(1, len(ranked) + 1)
    for j in range(N_LEVELS):
        mask = 10 * hits >= j * len(relevant)
        if mask.any():
            out[j] = precision[mask].max()
    return out


def average_precision(ranked, relevant):
    """AP = (1 / |pertinents|) * somme_i P(i) * rel_i
    Un document pertinent non retrouvé compte pour 0. MAP = moyenne des AP."""
    if not relevant:
        return 0.0
    rel = relevance_vector(ranked, relevant)
    precision = np.cumsum(rel) / np.arange(1, len(ranked) + 1)
    return float((precision * rel).sum() / len(relevant))


def pr_points(ranked, relevant):
    """Points de la courbe d'une requête (cours ch. 7, IV.2) : un point
    (rappel, précision) pour chaque document pertinent retrouvé."""
    mask = relevance_vector(ranked, relevant) == 1
    precision, recall = pr_curve(ranked, relevant)
    return recall[mask], precision[mask]


def interpolated_average_precision(ranked, relevant):
    """AP interpolée (cours ch. 7, IV.4 : « même chose » que l'AP, avec les
    précisions interpolées) : à chaque document pertinent retrouvé, on prend
    P_interp = max des précisions aux rappels >= au rappel atteint, on fait la
    somme et on divise par |pertinents|. MAP interpolée = moyenne sur les requêtes."""
    _, precision = pr_points(ranked, relevant)
    if not len(precision):
        return 0.0
    interp = np.maximum.accumulate(precision[::-1])[::-1]
    return float(interp.sum() / len(relevant))
