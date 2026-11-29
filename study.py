from time import perf_counter
import tracemalloc

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from algorithms import (
    compute_normalized_mutual_information, compute_pca_projection,
    custom_agglomerative_clustering, custom_birch_clustering, custom_dbscan,
    custom_kmeans_clustering,
)

METHODS = ("K-means", "DBSCAN", "Hierarchical", "BIRCH-style CF")
GEOMETRIES = ("Blobs", "Two moons", "Anisotropic", "Unequal density")


def make_dataset(geometry, n, dimensions, noise, seed):
    rng = np.random.default_rng(seed)
    truth = np.arange(n) % 2
    if geometry == "Two moons":
        theta = rng.uniform(0, np.pi, n)
        first = np.column_stack((np.cos(theta), np.sin(theta)))
        second = np.column_stack((1 - np.cos(theta), .5 - np.sin(theta)))
        signal = np.where(truth[:, None] == 0, first, second)
        signal += rng.normal(0, .06, (n, 2))
    else:
        signal = rng.normal(size=(n, 2))
        if geometry == "Unequal density":
            signal *= np.where(truth == 0, .18, .85)[:, None]
        else:
            signal *= .5
        signal[:, 0] += np.where(truth == 0, -1.4, 1.4)
        if geometry == "Anisotropic":
            signal = signal @ np.array([[1, .2], [1.1, 1.2]])
    extra = np.random.default_rng(seed + 10000).normal(0, noise, (dimensions - 2, n)).T
    order = rng.permutation(n)
    return np.column_stack((signal, extra))[order], truth[order]


def distance_cv(X, seed):
    rng = np.random.default_rng(seed + 30000)
    left = rng.integers(len(X), size=4096)
    right = (left + rng.integers(1, len(X), size=len(left))) % len(X)
    distances = np.linalg.norm(X[left] - X[right], axis=1)
    return distances.std() / distances.mean()


def fit_methods(X, seed, eps_quantile=.9, cf_ratio=.18, measure_memory=False):
    distances = cdist(X, X)
    eps = float(np.quantile(np.partition(distances, 4, axis=1)[:, 4], eps_quantile))
    threshold = float(cf_ratio * np.median(distances))
    del distances

    def cluster(method):
        if method == "K-means":
            return custom_kmeans_clustering(X, 2, seed), None
        if method == "DBSCAN":
            return custom_dbscan(X, eps, 5), None
        if method == "Hierarchical":
            return custom_agglomerative_clustering(X, 2), None
        return custom_birch_clustering(X, 2, threshold, seed)

    for method in METHODS:
        start = perf_counter()
        labels, cf_count = cluster(method)
        elapsed = perf_counter() - start
        peak = None
        if measure_memory:
            tracemalloc.start()
            try:
                cluster(method)
                peak = tracemalloc.get_traced_memory()[1] / 2**20
            finally:
                tracemalloc.stop()
        yield method, labels, elapsed, peak, cf_count, eps, threshold


def evaluate(truth, predicted):
    assigned = predicted >= 0
    scored = predicted.copy()
    scored[~assigned] = predicted.max() + 1 + np.arange((~assigned).sum())
    nmi = None
    if assigned.any():
        labels, inverse = np.unique(predicted[assigned], return_inverse=True)
        table = np.zeros((len(labels), 2), dtype=int)
        np.add.at(table, (inverse, truth[assigned]), 1)
        nmi = compute_normalized_mutual_information(table)
    return dict(ari=adjusted_rand_score(truth, scored), nmi_assigned=nmi,
                coverage=assigned.mean(), clusters=np.unique(predicted[assigned]).size)


def run_sweep(settings, seeds, eps_quantile=.9, cf_ratio=.18, measure_memory=False):
    records, example = [], None
    with threadpool_limits(limits=1):
        for geometry, n, dimensions, noise, use_pca in settings:
            for seed in seeds:
                data, truth = make_dataset(geometry, n, dimensions, noise, seed)
                cv_raw = distance_cv(data, seed)
                X, explained, pca_time = data, 1., 0.
                if use_pca:
                    start = perf_counter()
                    X, explained = compute_pca_projection(data, 2)
                    pca_time = perf_counter() - start
                cv_used = distance_cv(X, seed) if use_pca else cv_raw
                if example is None:
                    example = (X[:, :2], truth, {})
                capture = len(records) < len(METHODS)
                for method, predicted, seconds, peak, cfs, eps, threshold in fit_methods(
                        X, seed, eps_quantile, cf_ratio, measure_memory):
                    records.append(dict(
                        geometry=geometry, n=n, dimensions=dimensions, noise_sd=noise,
                        representation="PCA (2D)" if use_pca else "Raw", seed=seed,
                        method=method, fit_ms=1000 * seconds, peak_mib=peak, cf_count=cfs,
                        pca_ms=1000 * pca_time, explained_variance=explained,
                        distance_cv=cv_raw, fit_distance_cv=cv_used,
                        dbscan_eps=eps, cf_threshold=threshold, **evaluate(truth, predicted)))
                    if capture:
                        example[2][method] = predicted
    return pd.DataFrame(records), example
