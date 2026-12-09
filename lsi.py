# -*- coding: utf-8 -*-
"""LSI (SVD tronquée, k=100) pour la collection MEDLINE du projet.

Suit les équations du LAB 3 : Q_new = Q^T Tk Sk^-1 puis
RSV = Q_new Sk^2 Dk. La SVD creuse évite de densifier W.
Lancer depuis n'importe quel dossier : python lsi.py
Résultat : output/LSI_results.txt
"""

from pathlib import Path
import numpy as np
from scipy.sparse.linalg import svds
from preprocessing_indexing import OUT, load_index


# Valeur de k : on conserve 100 dimensions latentes.
K = 100


def factorize_lsi(W, k=K):
    """
    Effectue la SVD tronquée de la matrice W.

    Paramètres :
        W : matrice TF-IDF (termes × documents).
        k : nombre de dimensions latentes à conserver.

    Retourne :
        Tk : matrice des vecteurs singuliers gauches conservés.
        singular_values : valeurs singulières conservées, sous forme de vecteur.
        Dk : matrice des vecteurs singuliers droits conservés.
        k_eff : valeur effective de k utilisée.
    """
    # On vérifie que W possède au moins deux lignes et deux colonnes.
    # Sinon, la SVD tronquée ne peut pas être effectuée dans les conditions attendues.
    limit = min(W.shape)
    if limit < 2:
        raise ValueError("La matrice doit contenir au moins deux lignes et deux colonnes.")

    # svds nécessite k inférieur à la plus petite dimension de la matrice.
    # Si k est trop grand, on le réduit à limit - 1.
    k_eff = min(k, limit - 1)
    if k_eff < k:
        print(f"Attention : k={k} ramené à {k_eff} pour cette matrice.")

    
    U, singular_values, VT = svds(
        W.astype(np.float64), k=k_eff, which="LM", tol=1e-6
    )

    # svds renvoie les valeurs singulières dans l'ordre croissant.
    # On calcule donc les indices qui les réorganisent dans l'ordre décroissant.
    order = np.argsort(singular_values)[::-1]

    # U correspond ici à Tk 
    # singular_values à Sk (diagonale représentée en vecteur)
    # VT correspond à Dk.
    return U[:, order], singular_values[order], VT[order, :], k_eff


def rank_lsi(index, query_terms, Tk, singular_values, Dk):
    """
    Calcule le score RSV LSI de chaque document pour une requête.

    Paramètres :
        index : dictionnaire contenant notamment les termes, leur position et les documents.
        query_terms : termes de la requête après prétraitement.
        Tk : matrice des vecteurs singuliers gauches retenus.
        singular_values : valeurs singulières conservées.
        Dk : matrice des vecteurs singuliers droits retenus.

    Retourne :
        Liste de couples (identifiant du document, score RSV), triée par score décroissant.
    """
    # Crée un vecteur de requête q de taille égale au nombre de termes indexés.
    q = np.zeros(len(index["terms"]), dtype=np.float64)

    # set(query_terms) évite de traiter plusieurs fois un terme répété dans la requête.
    for term in set(query_terms):

        row = index["pos"].get(term)
        # Si le terme existe dans l'index, 1 sinon 0
        if row is not None:
            q[row] = 1.0

    # Projection de la requête dans l'espace latent :
    # q @ Tk projette q sur les dimensions latentes conservées.
    # Q_new = Q^T Tk Sk^-1, puis RSV = Q_new Sk^2 Dk.
    projected = (q @ Tk) * singular_values
    scores = projected @ Dk

    # Trie les indices des documents selon leurs scores
    order = np.argsort(-scores, kind="stable")

    # Associe chaque score à l'identifiant réel du document et convertit les types
    return [(int(index["docs"][j]), float(scores[j])) for j in order]


def main():
    # Charge la collection MEDLINE, les documents, les requêtes et la matrice TF-IDF.
    index = load_index()

    # Effectue la factorisation LSI de la matrice TF-IDF.
    # Tk, singular_values et Dk sont les facteurs conservés ; k_eff est le rang utilisé.
    Tk, singular_values, Dk, k_eff = factorize_lsi(index["TF_IDF"])

    lines = [
        "LSI — SVD tronquée de la matrice TF-IDF",
        f"Documents : {index['N']}",
        f"Rang latent k : {k_eff}",
        "Requêtes binaires après le prétraitement commun (LAB 3).",
        "",
    ]

    for qid, query in sorted(index["queries"].items()):
        terms = query["terms"]
        present = sorted(set(terms) & index["pos"].keys()) # Identifie les termes de la requête présents dans le vocabulaire indexé.
        absent = sorted(set(terms) - index["pos"].keys()) #Identifie les termes de la requête absents du vocabulaire indexé.

        lines.extend([
            f"Q{qid} : {query['text']}",
            f"Termes indexés : {', '.join(present) or '(aucun)' }",
            f"Termes absents : {', '.join(absent) or '(aucun)' }",
            "Rang\tDocument\tRSV",
        ])

        # Calcule le classement LSI de la requête et ajoute chaque ligne au rapport.
        lines.extend(
            f"{rank}\tD{doc_id}\t{score:.8f}"
            for rank, (doc_id, score) in enumerate(
                rank_lsi(index, terms, Tk, singular_values, Dk), 1
            )
        )
        lines.append("")

    output = Path(OUT) / "LSI_results.txt"
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Résultats LSI écrits dans : {output}")



if __name__ == "__main__":
    main()
