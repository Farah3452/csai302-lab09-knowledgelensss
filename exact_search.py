"""Cosine similarity and exact k-NN with NumPy only."""
import numpy as np


def cosine_similarity(matrix, query):
    """Cosine similarity between each row of `matrix` and `query` (zero vectors give 0.0)."""
    matrix = np.asarray(matrix, dtype=np.float64)
    query = np.asarray(query, dtype=np.float64)
    denom = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query)
    dots = matrix @ query
    return np.divide(dots, denom, out=np.zeros_like(dots), where=denom > 0)


def exact_knn(matrix, query, k):
    """Compare the query with EVERY stored vector; return [(index, score)] for the best k
    distinct rows, highest score first (ties broken by lower index for determinism)."""
    scores = cosine_similarity(matrix, query)
    k = min(k, len(scores))
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]
    return [(int(i), float(scores[i])) for i in order]
