from collections import deque
import numpy as np
from scipy.spatial.distance import cdist

def lance_williams_update(d_ac: float, d_bc: float, d_ab: float,
                          n_a: int, n_b: int, n_c: int, linkage: str) -> float:
    """Return the updated dissimilarity as a float without printing.

    Ward inputs/output are squared dissimilarities; see the task coefficients."""
    if linkage == "single": return min(d_ac,d_bc)
    if linkage == "complete": return max(d_ac,d_bc)
    if linkage == "average": return (n_a * d_ac + n_b * d_bc)/(n_a + n_b)
    return ((n_a+n_c)*d_ac + (n_b + n_c) * d_bc - n_c * d_ab) / (n_a + n_b + n_c)


def compute_normalized_mutual_information(contingency: np.ndarray) -> float:
    n, j = contingency.shape 
    N = np.sum(contingency)
    if N == 0:
        return 0.0
    pkj = contingency / N
    pk = np.sum(pkj,axis=1)
    pj = np.sum(pkj,axis=0)
    counter_HC = 0
    counter_HY = 0
    for item in pk:
        if item > 0:
            counter_HC += -item * np.log(item)
    for item in pj:
        if item > 0:
            counter_HY += -item * np.log(item)
    if counter_HC == 0 and counter_HY == 0: return 1.0
    if counter_HC == 0 or counter_HY == 0: return 0.0
    counter_ICY = 0
    for i in range(n):
        for k in range(j):
            if pk[i] == 0 or pj[k] == 0 or pkj[i][k] == 0:
                continue
            counter_ICY += pkj[i][k] * np.log((pkj[i][k]/(pk[i] * pj[k])))
    return counter_ICY / (np.sqrt(counter_HY * counter_HC))


def initialize_kmeans_plus_plus(X, k, seed):
    rng = np.random.default_rng(seed)
    centers = [X[rng.integers(len(X))]]
    nearest = cdist(X, centers, "sqeuclidean")[:, 0]
    for _ in range(1, k):
        total = nearest.sum()
        index = rng.choice(len(X), p=nearest / total) if total else rng.integers(len(X))
        center = X[index]
        centers.append(center)
        nearest = np.minimum(nearest, cdist(X, center[None, :], "sqeuclidean")[:, 0])
    return np.asarray(centers)


def custom_kmeans_clustering(X, k, seed, max_iters=100):
    centers = initialize_kmeans_plus_plus(X, k, seed)
    labels = np.full(len(X), -1)
    for _ in range(max_iters):
        new_labels = cdist(X, centers, "sqeuclidean").argmin(axis=1)
        if np.array_equal(labels, new_labels):
            break
        labels = new_labels
        for cluster in range(k):
            members = X[labels == cluster]
            if len(members):
                centers[cluster] = members.mean(axis=0)
    return cdist(X, centers, "sqeuclidean").argmin(axis=1)


def custom_dbscan(X, eps, min_pts):
    labels = np.full(len(X), -2)
    cluster = 0
    queued = np.zeros(len(X), dtype=bool)

    def neighbors(index):
        distances = cdist(X[index:index + 1], X, "sqeuclidean")[0]
        return np.flatnonzero(distances <= eps**2)

    for index in range(len(X)):
        if labels[index] != -2:
            continue
        nearby = neighbors(index)
        if len(nearby) < min_pts:
            labels[index] = -1
            continue
        labels[index] = cluster
        queue = deque(nearby[nearby != index])
        queued[nearby] = True
        queued[index] = False
        while queue:
            point = queue.popleft()
            queued[point] = False
            if labels[point] == -1:
                labels[point] = cluster
            elif labels[point] == -2:
                labels[point] = cluster
                nearby = neighbors(point)
                if len(nearby) >= min_pts:
                    candidates = nearby[(labels[nearby] < 0) & ~queued[nearby]]
                    queued[candidates] = True
                    queue.extend(candidates)
        cluster += 1
    return labels


def custom_agglomerative_clustering(X, k):
    distances = cdist(X, X)
    np.fill_diagonal(distances, np.inf)
    groups = [[i] for i in range(len(X))]
    for _ in range(len(X) - k):
        a, b = np.unravel_index(distances.argmin(), distances.shape)
        updated = lance_williams_update(distances[a], distances[b], distances[a, b],
                                        len(groups[a]), len(groups[b]), 0, "average")
        updated[[a, b]] = np.inf
        distances[a] = updated
        distances[:, a] = updated
        distances[b] = np.inf
        distances[:, b] = np.inf
        groups[a].extend(groups[b])
        groups[b].clear()
    labels = np.empty(len(X), dtype=int)
    for label, members in enumerate(group for group in groups if group):
        labels[members] = label
    return labels


def custom_birch_clustering(X, k, threshold, seed):
    n, d = X.shape
    counts = np.zeros(n, dtype=int)
    sums = np.zeros((n, d))
    sums_of_squares = np.zeros(n)
    centers = np.zeros((n, d))
    used = 0
    for point in X:
        nearest = cdist(point[None, :], centers[:used], "sqeuclidean").argmin() if used else 0
        count = counts[nearest] + 1
        linear_sum = sums[nearest] + point
        squared_sum = sums_of_squares[nearest] + point @ point
        center = linear_sum / count
        radius_squared = max(0, squared_sum / count - center @ center)
        if used == 0 or radius_squared > threshold**2:
            nearest = used
            used += 1
            count, linear_sum, squared_sum, center = 1, point, point @ point, point
        counts[nearest] = count
        sums[nearest] = linear_sum
        sums_of_squares[nearest] = squared_sum
        centers[nearest] = center

    centers = centers[:used]
    center_labels = custom_kmeans_clustering(centers, min(k, used), seed)
    labels = np.empty(n, dtype=int)
    for start in range(0, n, 64):
        closest = cdist(X[start:start + 64], centers, "sqeuclidean").argmin(axis=1)
        labels[start:start + 64] = center_labels[closest]
    return labels, used


def compute_pca_projection(X, n_components):
    centered = X - X.mean(axis=0)
    _, singular_values, vectors = np.linalg.svd(centered, full_matrices=False)
    variance = singular_values**2
    explained = variance[:n_components].sum() / variance.sum()
    return centered @ vectors[:n_components].T, explained
