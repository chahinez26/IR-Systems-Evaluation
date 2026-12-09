"""
VSM (TF-IDF + cosinus) pour la collection MEDLINE du projet.

Le code utilise le prétraitement, l'index et les requêtes construits
dans preprocessing_indexing.py.

Résultat :
    output/VSM_results.txt
"""

from pathlib import Path
import numpy as np

from preprocessing_indexing import BASE, OUT, load_index


def rank_vsm(index, query_terms):
    """Classe les documents selon leur similarité cosinus avec la requête."""

    W = index["TF_IDF"]

    # vecteur de requête initialisé à zéro = taille correspond au nombre de termes du vocabulaire.
    q = np.zeros(len(index["terms"]), dtype=np.float64)

    for term in set(query_terms):

        # Recherche de la position du terme dans le vocabulaire.
        row = index["pos"].get(term)

        # Si le terme est connu, = 1 
        if row is not None:
            q[row] = 1.0

    # Calcul de la norme du vecteur de requête
    q_norm = np.linalg.norm(q)
    doc_norms = np.sqrt(np.asarray(W.power(2).sum(axis=0)).ravel())
    dots = np.asarray(q @ W).ravel()
    denom = q_norm * doc_norms

    # Calcul du cosinus pour chaque document.
    # Si le dénominateur est nul, le score reste égal à zéro
    
    scores = np.divide(
        dots,
        denom,
        out=np.zeros_like(dots),
        where=denom > 0
    )

    
    order = np.argsort(-scores, kind="stable")

    return [
        (int(index["docs"][j]), float(scores[j]))
        for j in order
    ]


def main():
    
    index = load_index()
    lines = [
        "VSM — TF-IDF et similarité cosinus",
        f"Documents : {index['N']}",
        "Requête binaire après le prétraitement commun (LAB 2).",
        ""
    ]

    for qid, query in sorted(index["queries"].items()):
        terms = query["terms"]

        # Séparation des termes :
        # - present : termes présents dans le vocabulaire de l'index.
        # - absent  : termes inconnus de l'index.
        present = sorted(set(terms) & index["pos"].keys())
        absent = sorted(set(terms) - index["pos"].keys())

        lines.extend([
            f"Q{qid} : {query['text']}",
            f"Termes indexés : {', '.join(present) or '(aucun)'}",
            f"Termes absents : {', '.join(absent) or '(aucun)'}",
            "Rang\tDocument\tScore"
        ])

        lines.extend(
            f"{rank}\tD{doc_id}\t{score:.8f}"
            for rank, (doc_id, score) in enumerate(rank_vsm(index, terms), 1)
        )

        lines.append("")

    output = Path(OUT) / "VSM_results.txt"
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Résultats VSM écrits dans : {output}")


# Ce bloc s'exécute uniquement lorsque le fichier est lancé directement.
if __name__ == "__main__":
    main()
