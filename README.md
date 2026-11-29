# Clustering Lab

**How do clustering algorithms respond to cluster geometry, irrelevant dimensions and dataset size?**

Clustering Lab is an interactive study built on my COL2010 clustering homework at IIT Delhi. It compares implementations of K-means, DBSCAN, average-linkage hierarchical clustering and a BIRCH-style clustering-feature method across controlled experiments. A Streamlit interface lets you explore the resulting clusters, quality metrics, runtime and memory.

![Benchmark results showing PCA, distance concentration and runtime](results/summary.png)

## Key findings

The table shows mean adjusted Rand index (ARI) across five seeds on synthetic datasets with 300 points. An ARI of 1 indicates exact recovery of the planted groups.

| Dataset | K-means | DBSCAN | Average linkage | BIRCH-style CF |
|---|---:|---:|---:|---:|
| Blobs | **0.987** | 0.896 | 0.981 | 0.981 |
| Two moons | 0.287 | **0.503** | 0.444 | 0.212 |
| Anisotropic clusters | 0.813 | **0.881** | 0.879 | 0.680 |
| Unequal density | **0.889** | 0.858 | 0.723 | 0.296 |

- **Geometry matters.** K-means performed well on the spherical blobs, while its centroid-based boundary struggled to recover the two curved moons.
- **DBSCAN is sensitive to its radius.** On the same five moon datasets, increasing the neighbor-distance quantile from 0.90 to 0.95 raised mean ARI from 0.503 to 0.885. The radius is selected using the data and the chosen quantile.
- **Distances concentrate with noise dimensions.** In the blob experiment, the coefficient of variation of sampled pairwise distances fell from 0.619 in two dimensions to 0.062 in 128 dimensions.
- **PCA can change the outcome.** At 128 dimensions, projecting to two principal components increased K-means ARI from 0.329 to 0.696. In a separate 32-dimensional setting it decreased the BIRCH-style method's ARI from 0.973 to 0.463.

These findings describe the included synthetic data, parameter rules and five-seed runs. The results are not universal rankings of the algorithms.

## Explore the app

The Streamlit app has three views:

1. **Geometry** displays the planted groups and each algorithm's predictions on blobs, two moons, anisotropic clusters or clusters with unequal density.
2. **Dimensions & PCA** adds independent Gaussian noise features to two signal coordinates. Compare the raw data with a two-component PCA projection, adjust noise scale and inspect ARI and distance concentration.
3. **Sample size** measures fitting time and peak traced memory allocation as the dataset grows from 100 to 800 points.

Each view provides a results table and CSV download. DBSCAN noise is shown separately, and the tables include coverage alongside quality metrics.

## Getting started

Python 3.11 or 3.12 is recommended. From the project directory on macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows, activate the virtual environment with `.venv\Scripts\activate` before installing the requirements.

To regenerate the benchmark CSVs:

```bash
python benchmark.py
```

The command overwrites the benchmark CSVs in `results/`. Timing and memory measurements depend on the machine.

## Experiment design

Each condition uses five random seeds in the included benchmark. Within a seed, all four algorithms receive the same points. K-means, average linkage and the BIRCH-style method receive the true target of two clusters. DBSCAN determines its cluster count.

The dimension experiment compares two signal features plus 0, 6, 30, 62 or 126 Gaussian noise features. PCA centers each feature and retains two components. The sample-size experiment measures each fit separately, with parameter selection and scoring outside the timer. Memory uses `tracemalloc`, so the figure represents traced peak allocations during fitting.

**ARI** compares predicted clusters with planted labels, adjusting for chance. For full-data ARI, each DBSCAN noise point is scored as a separate singleton. **Coverage** gives the fraction assigned to a cluster. NMI is calculated on assigned points, so interpret it alongside coverage.

See [REPORT.md](REPORT.md) for the full protocol, formulas, complexity analysis and limitations.

## Methods and implementation

| Method | Implementation |
|---|---|
| K-means | K-means++ initialization followed by Lloyd assignment and centroid updates |
| DBSCAN | Density expansion using a queue and exhaustive neighbor searches |
| Hierarchical | Average linkage with a dense distance matrix and Lance–Williams updates |
| BIRCH-style CF | Radius-limited, flat clustering-feature summaries followed by K-means on summary centers |

The BIRCH-style implementation uses a flat list of clustering features and clusters their centers without weighting by summary size. The original BIRCH algorithm uses a CF tree. K-means++ sampling and feature-wise PCA centering were corrected when extending the homework. SciPy provides distance primitives, and scikit-learn provides the ARI metric.

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Streamlit controls, plots and downloads |
| `algorithms.py` | Clustering, PCA and NMI implementations |
| `study.py` | Data generation, algorithm evaluation and experiment sweeps |
| `benchmark.py` | Reproducible benchmark configurations |
| `results/` | Per-run CSVs and summary figure |
| `REPORT.md` | Detailed results and analysis |

## References

- Zhang, Ramakrishnan and Livny, *BIRCH: An Efficient Data Clustering Method for Very Large Databases* (1996). [Paper](https://www2.cs.sfu.ca/CourseCentral/459/han/papers/zhang96.pdf)
- Beyer et al., *When Is “Nearest Neighbor” Meaningful?* (1999). [Paper](https://research.cs.wisc.edu/techreports/1998/TR1377.pdf)
