"""
VSM (TF-IDF + cosinus) pour la collection MEDLINE du projet.

Le code utilise le prétraitement, l'index et les requêtes construits
dans preprocessing_indexing.py.

Exécution :
    python vsm.py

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

    # Calcul de la norme de chaque document.
    # W.power(2) élève chaque poids TF-IDF au carré.
    # sum(axis=0) additionne les carrés pour chaque document.
    # sqrt() permet d'obtenir la norme.
    doc_norms = np.sqrt(np.asarray(W.power(2).sum(axis=0)).ravel())

    # Calcul du produit scalaire entre la requête et tous les documents.
    # Le résultat contient un score par document.
    dots = np.asarray(q @ W).ravel()

    # Dénominateur de la formule du cosinus :
    # norme de la requête multipliée par la norme du document.
    denom = q_norm * doc_norms

    # Calcul du cosinus pour chaque document.
    # Si le dénominateur est nul, le score reste égal à zéro
    # pour éviter une division par zéro.
    scores = np.divide(
        dots,
        denom,
        out=np.zeros_like(dots),
        where=denom > 0
    )

    # Tri des documents selon leurs scores, du plus grand au plus petit.
    # stable conserve l'ordre initial lorsque plusieurs scores sont égaux.
    order = np.argsort(-scores, kind="stable")

    # Construction de la liste finale :
    # (identifiant du document, score de similarité).
    return [
        (int(index["docs"][j]), float(scores[j]))
        for j in order
    ]


def main():
    # Chargement de l'index déjà préparé.
    # Il contient notamment les documents, le vocabulaire, la matrice TF-IDF
    # et les requêtes prétraitées.
    index = load_index()

    # Création de l'en-tête du fichier de résultats.
    lines = [
        "VSM — TF-IDF et similarité cosinus",
        f"Documents : {index['N']}",
        "Requête binaire après le prétraitement commun (LAB 2).",
        ""
    ]

    # Parcours des requêtes dans l'ordre croissant de leurs identifiants.
    for qid, query in sorted(index["queries"].items()):

        # Récupération des termes prétraités de la requête.
        terms = query["terms"]

        # Séparation des termes :
        # - present : termes présents dans le vocabulaire de l'index.
        # - absent  : termes inconnus de l'index.
        present = sorted(set(terms) & index["pos"].keys())
        absent = sorted(set(terms) - index["pos"].keys())

        # Ajout de l'identifiant, du texte de la requête,
        # des termes présents/absents et de l'en-tête du classement.
        lines.extend([
            f"Q{qid} : {query['text']}",
            f"Termes indexés : {', '.join(present) or '(aucun)'}",
            f"Termes absents : {', '.join(absent) or '(aucun)'}",
            "Rang\tDocument\tScore"
        ])

        # Calcul du classement de la requête puis ajout des résultats.
        # enumerate(..., 1) numérote les rangs à partir de 1.
        lines.extend(
            f"{rank}\tD{doc_id}\t{score:.8f}"
            for rank, (doc_id, score) in enumerate(rank_vsm(index, terms), 1)
        )

        # Ligne vide pour séparer les résultats des requêtes.
        lines.append("")

    # Définition du chemin de sortie du fichier texte.
    output = Path(OUT) / "VSM_results.txt"

    # Écriture de toutes les lignes dans le fichier, en UTF-8.
    output.write_text("\n".join(lines), encoding="utf-8")

    # Affichage d'un message confirmant la création du fichier.
    print(f"Résultats VSM écrits dans : {output}")


# Ce bloc s'exécute uniquement lorsque le fichier est lancé directement.
if __name__ == "__main__":
    main()
