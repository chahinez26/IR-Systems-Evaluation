# -*- coding: utf-8 -*-
"""Tests des métriques : python test_metrics.py
1) exemple calculé à la main ; 2) comparaison avec trec_eval si pytrec_eval est installé."""
from math import log2, isclose

import metrics_part1 as m1
import metrics_part2 as m2
from evaluate import load_qrels, load_rankings


def test_hand_example():
    ranked = [1, 2, 3, 4, 5, 6]                  # pertinents aux rangs 1, 3, 6
    relevant = {1, 3, 6, 9}                      # le document 9 n'est jamais retrouvé
    p, r, f = m1.precision_recall_f1(ranked, relevant, 5)
    assert isclose(p, 2 / 5) and isclose(r, 2 / 4) and isclose(f, 4 / 9)
    assert isclose(m1.average_precision(ranked, relevant), (1 + 2 / 3 + 3 / 6) / 4)
    expected = [1, 1, 1, 2 / 3, 2 / 3, 2 / 3, .5, .5, 0, 0, 0]
    assert all(isclose(a, b) for a, b in zip(m1.interpolated_pr(ranked, relevant), expected))
    assert isclose(m1.interpolated_average_precision(ranked, relevant), (1 + 2 / 3 + .5) / 4)
    assert isclose(m2.precision_at_k(ranked, relevant, 5), .4)
    assert isclose(m2.r_precision(ranked, relevant), .5)
    assert m2.reciprocal_rank(ranked, relevant) == 1
    assert m2.reciprocal_rank([2, 4, 3], relevant) == 1 / 3
    dcg = 1 + 1 / log2(3) + 1 / log2(6)
    idcg = 1 + 1 + 1 / log2(3) + 1 / log2(4)
    assert isclose(m2.dcg_at_k(ranked, relevant, 20, "log2_i"), dcg)
    assert isclose(m2.ndcg_at_k(ranked, relevant, 20, "log2_i"), dcg / idcg)
    dcg2 = 1 + 1 / log2(4) + 1 / log2(7)
    assert isclose(m2.dcg_at_k(ranked, relevant, 20, "log2_i_plus_1"), dcg2)
    assert isclose(m2.gain_percent(0.6, 0.5), 20)


def test_course_examples():
    """Exemples corrigés du cours, chapitre 7."""
    rel = {1, 4, 6, 10}                                   # exercice systèmes A et B
    for docs, p, r in (([5, 1, 6, 2], .5, .5), ([7, 8, 1, 6, 2, 10, 9], 3 / 7, .75)):
        got = m1.precision_recall_f1(docs, rel, len(docs))
        assert isclose(got[0], p) and isclose(got[1], r)
    # précision moyenne : pertinents aux rangs 1, 2, 4, 6, 13, 14
    ranked, rel = list(range(1, 15)), {1, 2, 4, 6, 13, 14}
    assert isclose(m1.average_precision(ranked, rel), (1 + 1 + .75 + 4 / 6 + 5 / 13 + 6 / 14) / 6)
    assert isclose(m1.interpolated_average_precision(ranked, rel),
                   (1 + 1 + .75 + 4 / 6 + 6 / 14 + 6 / 14) / 6)
    # P@X, R-Précision (R = 8) et rang réciproque
    ranked, rel = list(range(1, 16)), {3, 5, 6, 9, 10, 13}
    assert [m2.precision_at_k(ranked, rel, k) for k in (5, 10, 15)] == [2 / 5, 5 / 10, 6 / 15]
    assert m2.r_precision(ranked, rel | {101, 102}) == 3 / 8
    assert m2.reciprocal_rank(ranked, rel) == 1 / 3
    # DCG10 et IDCG10 (degrés de pertinence)
    import numpy as np
    g = np.array([.3, .2, .3, 0, 0, .4, .5, 0, .3, 0])
    assert abs(m2._dcg(g, "log2_i") - 1.117) < 1e-3
    assert abs(m2._dcg(np.sort(g)[::-1], "log2_i") - 1.445) < 1e-3


def test_against_trec_eval():
    try:
        import pytrec_eval
    except ImportError:
        print("pytrec_eval absent : comparaison ignorée")
        return
    qrels, rankings = load_qrels(), load_rankings()
    ev = pytrec_eval.RelevanceEvaluator(
        {str(q): {str(d): 1 for d in r} for q, r in qrels.items()},
        {"map", "P", "recall", "Rprec", "recip_rank", "ndcg_cut"})
    n = 0
    for name, runs in rankings.items():
        ref = ev.evaluate({str(q): {str(d): float(len(docs) - i) for i, d in enumerate(docs)}
                           for q, docs in runs.items()})
        for q, docs in runs.items():
            rel, t = qrels[q], ref[str(q)]
            p, r, _ = m1.precision_recall_f1(docs, rel, 20)
            pairs = [(p, t["P_20"]), (r, t["recall_20"]),
                     (m1.average_precision(docs, rel), t["map"]),
                     (m2.precision_at_k(docs, rel, 5), t["P_5"]),
                     (m2.precision_at_k(docs, rel, 10), t["P_10"]),
                     (m2.r_precision(docs, rel), t["Rprec"]),
                     (m2.reciprocal_rank(docs, rel), t["recip_rank"]),
                     (m2.ndcg_at_k(docs, rel, 20, "log2_i_plus_1"), t["ndcg_cut_20"])]
            for ours, theirs in pairs:
                assert isclose(ours, theirs, abs_tol=1e-9), (name, q, ours, theirs)
                n += 1
    print(f"{n} valeurs identiques à trec_eval")


def test_interpolation_brute_force():
    qrels, rankings = load_qrels(), load_rankings()
    for runs in rankings.values():
        for q, docs in runs.items():
            points, h = [], 0
            for i, d in enumerate(docs, 1):
                h += d in qrels[q]
                points.append((h, h / i))
            R = len(qrels[q])
            ref = [max([p for h, p in points if 10 * h >= j * R], default=0) for j in range(11)]
            assert all(isclose(a, b, abs_tol=1e-12)
                       for a, b in zip(m1.interpolated_pr(docs, qrels[q]), ref))


if __name__ == "__main__":
    test_hand_example()
    test_course_examples()
    test_against_trec_eval()
    test_interpolation_brute_force()
    print("Tous les tests sont passés.")
