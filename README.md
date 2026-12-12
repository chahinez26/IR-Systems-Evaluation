---
{
  "id": "file_e2cpt3v5",
  "filetype": "document",
  "filename": "README",
  "created_at": "2026-12-09T17:52:30.992Z",
  "updated_at": "2026-12-09T17:52:31.115Z",
  "meta": {
    "location": "/"
  }
}
---
# Évaluation de systèmes de recherche d'information

Projet de groupe – Recherche d'Information, M2 SII, USTHB (2026/2027).

## But du projet

Évaluer et comparer, sur un benchmark réel (la collection **MEDLINE**), les modèles de recherche d'information implémentés lors des TP précédents, afin d'identifier le plus performant.

## Données

| Fichier | Contenu |
|---|---|
| `MED.ALL` | 1 033 résumés médicaux (documents) |
| `MED.QRY` | 30 requêtes |
| `MED.REL` | jugements de pertinence (qrels) |

Source : http://ir.dcs.gla.ac.uk/resources/test_collections/medl/

## Modèles évalués (11)

 1. Espace vectoriel (VSM, cosinus)
 2. LSI (k = 100)
 3. BIR classique sans données de pertinence
 4. BIR classique avec données de pertinence
 5. BIR étendu sans données de pertinence
 6. BIR étendu avec données de pertinence
 7. BM25 (k1 = 1,2 ; b = 0,75)
 8. Modèle de langue – MLE
 9. Modèle de langue – Add-1 (Laplace)
10. Modèle de langue – Jelinek-Mercer (λ = 0,2)
11. Modèle de langue – Dirichlet

Tous les modèles partagent le même prétraitement : minuscules, tokenisation par expression régulière, stop-words, stemming Porter, pondération TF-IDF.

## Métriques

Précision, rappel, F1, courbes précision-rappel (brute et interpolée), MAP et MAP interpolée, P@5, P@10, R-Precision, Reciprocal Rank, DCG@20, nDCG@20, et Gain (%) sur les 10 premières requêtes (nDCG@20).

## Organisation de l'équipe

| Membre | Tâche | Responsable |
| :--- | :--- | :--- |
| 1 | Prétraitement, indexation, VSM, LSI | Benaicha Chahinez |
| 2 | BIR et BM25 | Berbachi serir kaouthar |
| 3 | Modèles de langue | Louriachi Meriem |
| 4 | Métriques d'évaluation | Mamen chahd dhikra |
| 5 | Learning to Rank (bonus) | louri issra |
| 6 | Interface, intégration, rapport | Saidani Nour |

## Démarrage rapide

```bash
pip install -r requirements.txt
```

## Évaluation (métriques)

```bash
python evaluate.py       # tableaux dans results/metrics/, courbes dans results/figures/
python test_metrics.py   # tests des métriques
```

Définitions et choix d'implémentation : `docs/explication_partie_metriques.txt`.
