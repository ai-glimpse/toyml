# AGNES

## Algorithm

Agglomerative nesting starts with one cluster per observation and repeatedly merges
the closest pair using Lance-Williams distance updates. Single, complete, and average
linkage define cluster distance using the minimum, maximum, and mean pairwise
observation distances respectively.

## Inputs and limitations

- Pass a non-empty rectangular list of finite numeric observations and choose
  `1 <= n_cluster <= len(samples)`.
- Choose `linkage` from `"single"`, `"complete"`, or `"average"`. Equal merge
  distances break ties by choosing the lexicographically smallest cluster index pair.
- Distances are Euclidean; scale features before fitting when their units differ.
- Pairwise distances require quadratic memory, so use small teaching datasets.
- `linkage_matrix_` stores merge history rows `[left_id, right_id, distance, cluster_size]`,
  and `distance_matrix_` stores the symmetric final cluster distance matrix with zero diagonal.
- `fit_predict` returns a copy of `labels_` in input row order.
- A failed refit preserves the previous fitted result.

## Minimal example

```python
from toyml.clustering import AGNES

samples = [[0.0], [0.1], [4.0], [4.1]]
model = AGNES(n_cluster=2, linkage="average")
print(model.fit_predict(samples))
```

## API

::: toyml.clustering.agnes
