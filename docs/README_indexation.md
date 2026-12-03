# Prétraitement et indexation MEDLINE – `preprocessing_indexing.py`

Ce script construit l'index commun du projet (collection MEDLINE) avec le même pipeline que les LAB 1 à 4. Tous les modèles (VSM, LSI, BIR, BM25, modèles de langue) partent de cet index, pour que la comparaison soit équitable.

## 1. Entrées (dossier `data/`)

| Fichier | Contenu |
|---|---|
| `med.tar.gz` | archive MEDLINE, extraite automatiquement si les 3 fichiers ci-dessous sont absents |
| `MED.ALL` | 1 033 documents (format `.I id` / `.W texte`) |
| `MED.QRY` | 30 requêtes (même format) |
| `MED.REL` | jugements de pertinence, lignes `qid 0 docid 1` (696 au total) |

## 2. Pipeline de prétraitement

1. Passage en minuscules
2. Tokenisation avec le même `RegexpTokenizer` que dans les TP
3. Suppression des stop-words (liste anglaise NLTK)
4. Stemming Porter

Les documents et les requêtes passent par exactement le même pipeline.

Poids TF-IDF (formule du cours) :

```
w(t,d) = freq(t,d) / max_freq(d) × log10(1 + N / n_t)
```

- `freq(t,d)` : nombre d'occurrences du terme `t` dans le document `d`
- `max_freq(d)` : fréquence du terme le plus fréquent du document `d`
- `N` : nombre de documents (1 033)
- `n_t` : nombre de documents contenant le terme `t`

## 3. Fonctions du script

| Fonction | Rôle |
|---|---|
| `preprocess(text)` | texte → liste de termes (minuscules, tokenisation, stop-words, Porter). Les répétitions sont conservées. À utiliser pour traiter toute nouvelle requête. |
| `ensure_data()` | vérifie que `MED.ALL`, `MED.QRY` et `MED.REL` sont dans `data/` ; sinon les extrait de `med.tar.gz`. |
| `read_med_file(path)` | lit `MED.ALL` ou `MED.QRY` et renvoie `{id: texte}` (identifiants entiers). |
| `read_qrels(path)` | lit `MED.REL` et renvoie `{qid: [ids des documents pertinents]}`. |
| `build_index()` | fonction principale : prétraite tout, calcule les matrices et écrit tous les fichiers de `output/`. Appelée quand on lance le script. |
| `load_index()` | recharge l'index déjà calculé, sans refaire le prétraitement (voir section 5). |

Ce que calcule `build_index()`, dans l'ordre :

1. lecture des documents, des requêtes et des qrels ;
2. prétraitement de chaque document, puis comptage des fréquences `freq[d][t]` ;
3. vocabulaire trié et matrice des fréquences brutes `TF` (termes × documents, creuse) ;
4. `n_i` (nombre de documents par terme), `dl` (longueur de chaque document), `avdl` (longueur moyenne), `idf` ;
5. matrice `TF_normalized` (`freq / max_freq`) et matrice `TF_IDF` ;
6. écriture des fichiers texte, des matrices et des JSON.

## 4. Sorties (dossier `output/`)

| Fichier | Contenu |
|---|---|
| `TF.npz` | fréquences brutes `freq(t,d)` (matrice creuse termes × docs) |
| `TF_normalized.npz` | TF normalisé `freq / max_freq(d)` |
| `TF_IDF.npz` | poids TF-IDF |
| `DocTermWeight_Porter.txt` | `<doc> <terme> <freq> <poids>` (format du LAB 1, documents notés `D1`, `D2`…) |
| `InvertedIndexWeight_Porter.txt` | `<terme> <doc> <freq> <poids>` (index inversé, format du LAB 1) |
| `queries_preprocessed.json` | les 30 requêtes : texte original et termes après prétraitement |
| `qrels.json` | `{qid: [documents pertinents]}` |
| `vocab.json` | liste des documents (colonnes) et des termes (lignes) |
| `stats_arrays.npz` | `n_i`, `dl`, `idf` |
| `stats.json` | statistiques globales : `N`, taille du vocabulaire, `avdl`, taille de la collection… |

Dans les matrices, les lignes suivent l'ordre de `terms` et les colonnes l'ordre de `docs`.

## 5. Utiliser l'index dans vos fichiers : `load_index()`

Lancez d'abord `python preprocessing_indexing.py` une fois (installation : `pip install nltk numpy scipy`). Ensuite, dans votre code, placez-vous dans le dossier du script et écrivez :

```python
from preprocessing_indexing import load_index, preprocess

idx = load_index()
```

`idx` est un dictionnaire :

| Clé | Contenu |
|---|---|
| `idx["TF"]` (alias `idx["F"]`) | matrice creuse des fréquences brutes |
| `idx["TF_norm"]` | matrice creuse `freq / max_freq` |
| `idx["TF_IDF"]` (alias `idx["W"]`) | matrice creuse TF-IDF |
| `idx["docs"]` | identifiants des documents (entiers 1 à 1033), ordre des colonnes |
| `idx["terms"]` | vocabulaire trié, ordre des lignes |
| `idx["pos"]` | dictionnaire terme → numéro de ligne |
| `idx["n_i"]` | nombre de documents contenant chaque terme |
| `idx["dl"]` / `idx["avdl"]` | longueur de chaque document / longueur moyenne |
| `idx["idf"]` | `log10(1 + N / n_t)` pour chaque terme |
| `idx["N"]` | nombre de documents |
| `idx["queries"]` | `{qid: {"text": ..., "terms": [...]}}` |
| `idx["qrels"]` | `{qid: [documents pertinents]}` |

### Exemples

Vecteur binaire d'une requête (comme au LAB 3) :

```python
import numpy as np

q = np.zeros(len(idx["terms"]))
for t in set(idx["queries"][1]["terms"]):
    if t in idx["pos"]:          # un terme absent de l'index est ignoré
        q[idx["pos"][t]] = 1
```

Conversion en matrice dense, par exemple pour la SVD de la LSI :

```python
W = idx["TF_IDF"].toarray()     # taille (nb_termes, 1033)
```

Fréquence d'un terme dans un document :

```python
j = idx["docs"].index(13)        # colonne du document 13
i = idx["pos"]["fetal"]          # ligne du terme (s'il est dans le vocabulaire)
idx["TF"][i, j]
```

Traiter une requête libre avec le même pipeline :

```python
termes = preprocess("blood flow in the lung")
```

### Quelle matrice pour quel modèle

| Modèle | Matrice |
|---|---|
| VSM, LSI | `TF_IDF` |
| BIR classique et étendu | présence/absence (`TF > 0`), `n_i`, `qrels` pour la version avec pertinence |
| BM25 | `TF`, `dl`, `avdl` |
| Modèles de langue (MLE, Add-1, Jelinek-Mercer, Dirichlet) | `TF` |

### À retenir

- Les identifiants de documents et de requêtes sont des **entiers**, comme dans `MED.REL`.
- Les paramètres du Lab 5 diffèrent de certains TP : LSI k = 100, BM25 k1 = 1,2 et b = 0,75, Jelinek-Mercer λ = 0,2.
