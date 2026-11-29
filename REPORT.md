# Comparative study of clustering algorithms

K-means recovered nearly all labels on spherical blobs, whereas DBSCAN had the highest agreement on two moons under the default parameter rules. As the number of noise dimensions increased from 2 to 128 total dimensions, pairwise Euclidean distances became much more similar relative to their mean. PCA often changed clustering quality, sometimes for the worse. The benchmark compares the submitted HW3 algorithms and reports their sensitivity to the chosen settings.

## Experimental design

The geometry suite uses 300 points from two planted clusters and four geometries. Blobs have roughly spherical spread, Two moons has two curved groups, Anisotropic stretches and shears two blobs, and Unequal density uses different within-group spreads. The dimensional suite holds the two signal coordinates fixed within each seed and adds independent Gaussian noise features to reach 2, 8, 32, 64 and 128 total dimensions. Each dataset is clustered in its raw coordinates and after retaining two principal components. PCA centers each column before SVD. It uses the original units and performs no variance scaling. Reducing to two components at two input dimensions serves as a control.

Every benchmark condition uses five seeds. At each seed the algorithms receive the same points in the same order. K-means, average-linkage hierarchical clustering and BIRCH-style CF are given the planted count of two groups. DBSCAN infers its group count. It uses minPts = 5, including the point itself, and a radius equal to the chosen quantile of distances to the fifth nearest point including self. The flat BIRCH-style variant uses a radius limit equal to 0.18 times the median pairwise distance by default. These two distance-based settings are recomputed in each representation using the features alone. They are fixed heuristics, so results depend on them.

Adjusted Rand index (ARI) checks agreement with the planted labels after correcting for chance. A score of one means exact agreement up to cluster naming. Each DBSCAN rejection is treated as a separate singleton for full-data ARI. Coverage reports the fraction assigned to a group. NMI on assigned points answers how consistent the retained labels are with the truth, so it should be read alongside coverage. Shaded bands in the app show the sample standard deviation across seeds.

## What the benchmark found

![Summary of the dimension and scale sweeps](results/summary.png)

| Geometry | K-means | DBSCAN | Average linkage | BIRCH-style CF |
|---|---:|---:|---:|---:|
| Blobs | .987 | .896 | .981 | .981 |
| Two moons | .287 | .503 | .444 | .212 |
| Anisotropic | .813 | .881 | .879 | .680 |
| Unequal density | .889 | .858 | .723 | .296 |

Values are mean ARI across five seeds. On Two moons, K-means assigns each point to its nearest centroid, so a two-centroid solution draws a straight boundary. DBSCAN can follow curved chains of neighboring core points. Its default radius fragmented the moons into 6.2 clusters on average despite .977 coverage. Changing the radius quantile from .90 to .95 on those same datasets raised mean ARI from .503 to .885 and lowered the mean group count to 3.2. The sensitivity CSV shows this is a tuning comparison on the same five seeds.

### Why distances concentrate

For independent Gaussian noise vectors with coordinate variance σ², the squared distance across m noise coordinates has mean 2mσ² and variance 8mσ⁴. Its relative standard deviation is √(2/m), which shrinks as m grows. The app measures the coefficient of variation of **ordinary** Euclidean distances from 4,096 sampled non-self pairs. The Gaussian calculation for squared distances explains the same qualitative effect. In the raw blob sweep, measured distance CV declined from .619 at 2 total dimensions to .062 at 128. The average distance can grow while its *relative* spread shrinks. Beyer et al. examine related concentration in nearest and farthest neighbor distances. [Paper](https://research.cs.wisc.edu/techreports/1998/TR1377.pdf)

### When PCA helps

At 128 dimensions, two-component PCA improved K-means ARI from .329 to .696. At 32, it lowered BIRCH-style CF ARI from .973 to .463. PCA preserves directions of high variance. A different geometry can put cluster information in a low-variance direction, and substantial noise can dominate or mix into leading components. PCA also changes distances, so the DBSCAN radius and CF threshold change with it. At 128 dimensions, the retained variance fraction was about .044. That fraction alone says little about how much label information survived.

## Runtime, memory and complexity

The scale suite uses 100, 200, 400 and 800 points with eight features including six noise coordinates. Timing measures the clustering fit, with generation, PCA, parameter estimation and scoring outside the timer. The parameter heuristics share a dense distance matrix and therefore add quadratic memory and O(n²d) distance work before fitting when used. The memory column is the peak allocation traced by Python's tracemalloc during a separate fit on the same features. Native allocations outside the tracer and input storage are outside the measurement. Times are local measurements on a Linux x86-64 AMD EPYC 7763 environment with one BLAS thread.

| Algorithm | Time for this implementation | Additional working memory | Mean fit at 800 points | Mean traced peak at 800 points |
|---|---|---|---:|---:|
| K-means | O(tnkd) for t Lloyd iterations | O(nk + nd + kd) | 0.84 ms | 0.064 MiB |
| DBSCAN | O(n²d) using an exhaustive scan for each visited point | O(n) for labels, queue and one distance row | 13.64 ms | 0.029 MiB |
| Average linkage | O(n²d + (n−k)n²) using repeated dense minimum searches | O(n²) | 102.47 ms | 4.984 MiB |
| BIRCH-style CF | O(nmd + t'mkd) with m active CFs and t' center-clustering iterations | O(nd + mk + m) including preallocated CF arrays and fixed-size assignment batches | 13.01 ms | 0.409 MiB |

Here n is sample size, d is dimension and k is target cluster count. Average linkage's traced peak rose from 0.084 to 4.984 MiB as n grew eightfold, close to the 64-fold growth expected of a dense matrix. BIRCH-style CF compressed 800 points into only about 585 summaries at the default threshold in eight dimensions. The amount of compression depends on the radius and the geometry. The original BIRCH algorithm uses a CF tree to organize its summaries. This HW3 variant scans a flat list and clusters the resulting centers without weighting by CF count. [Original BIRCH paper](https://www2.cs.sfu.ca/CourseCentral/459/han/papers/zhang96.pdf)

## What carried over from HW3

The project retains the Lloyd assignment and update loop, DBSCAN's breadth-first density expansion, the Lance–Williams linkage update, the CF count/sum/sum-of-squares summaries, SVD-based PCA and the geometric NMI formula. K-means++ now samples by squared distance. PCA now subtracts each feature's mean. Hierarchical clustering updates a dense distance matrix in place. Distance calculations use SciPy primitives, and scikit-learn supplies the ARI metric. The four clustering fits run through the HW3-derived implementations.

The results characterize this synthetic generator, parameter rules and sample-size range. They support comparisons within this benchmark. Alternative implementations, tuned thresholds and real datasets can produce different rankings.
