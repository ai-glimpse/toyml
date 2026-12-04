# Bisecting K-means

## Algorithm

Bisecting K-means starts with all observations in one cluster, then repeatedly
splits the leaf whose two-way K-means split produces the largest reduction in
within-cluster sum of squared errors. The splits form a binary cluster tree.

## Inputs and limitations

- Pass a non-empty rectangular list of finite numeric observations and an integer `1 <= k <= len(samples)`.
- Distances are Euclidean; scale features first when their units differ.
- Choose `centroids_init_method="random"` or `"kmeans++"` for each two-way K-means split.
- A leaf stays intact if its two-way split produces an empty child; other leaves can still split.
  Splitting stops when no leaf reduces the error further, producing fewer than `k` clusters with a warning log.
- Set `random_seed` to an integer for reproducible fits.
- `predict` accepts one finite sample with the training feature dimension and routes it down the fitted
  cluster tree. When computed floating-point distances to a node's two child centroids tie, the left child wins.
- `fit_predict` returns a copy of `labels_` in input row order.
- A failed refit preserves the previous fitted result.

## Minimal example

```python
from toyml.clustering import BisectingKMeans

samples = [[0.0], [0.1], [4.0], [4.1]]
model = BisectingKMeans(k=2, random_seed=42)
print(model.fit_predict(samples))
print(model.predict([0.2]))
print(model.cluster_tree_.get_clusters())
```

## API

[](){#kmeans-bisect}
::: toyml.clustering.bisecting_kmeans
    options:
        members:
        - BisectingKMeans
        - ClusterTree
