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

## Livrables

- Code source propre et exécutable
- Interface (Streamlit ou autre) : choix d'une requête, résultats classés, métriques, courbes précision-rappel
- Rapport de 10 à 20 pages : protocole expérimental, tableaux de métriques, courbes, captures de l'interface, analyse comparative
- Bonus (optionnel) : Learning to Rank, intégré au rapport et à l'interface

## Organisation de l'équipe

| Membre | Tâche | Responsable |
|---|---|---|
| 1 | Prétraitement, indexation, VSM, LSI | Chahinez |
| 2 | BIR et BM25 | Kaouthar |
| 3 | Modèles de langue | Meriem |
| 4 | Métriques d'évaluation | Chahd |
| 5 | Learning to Rank (bonus) | Issra |
| 6 | Interface, intégration, rapport | Nour |


## Démarrage rapide

```bash
pip install -r requirements.txt
```
