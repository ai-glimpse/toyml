# AdaBoost

## Algorithm

AdaBoost trains weak classifiers in sequence, increasing the weight of observations
that previous classifiers misclassified. Predictions combine the classifiers' votes,
weighted by their training errors. ToyML includes a one-dimensional threshold classifier
as a simple weak learner.

## Inputs and limitations

- Pass non-empty numeric feature lists and one binary label (`-1` or `1`) per observation.
- `OneDimensionClassifier` uses only the first feature. It searches thresholds between
  sorted distinct observations and considers both constant predictions. Threshold equality
  goes left. Equal errors prefer the lowest internal threshold, then the constant predictor;
  at a given threshold, positive-left precedes negative-left.
- Stump weights must be finite and non-negative with positive total mass; they are
  normalized internally. Constant features, repeated coordinates and single samples are supported.
- Choose a positive `n_weak_learner`. Custom learners need a no-argument constructor, `fit(dataset, weights, labels)` and
  `predict(sample)`. AdaBoost computes weighted errors from their predictions.
- A weak learner with zero weighted training error is retained with a finite vote weight
  of `1.0`, and training stops successfully.
- A weak learner with weighted training error at least `0.5` is discarded and training
  stops without a warning. If no weak learners have been retained, `fit` raises `ValueError`.
- `predict` accepts one finite sample with the fitted feature dimension; tied votes choose `+1`.
- A failed fit preserves the previous fitted result. Training weights and per-round
  predictions are local to training; the model retains only weighted learners and summaries.

## Minimal example

```python
from toyml.ensemble import AdaBoost
from toyml.ensemble.adaboost import OneDimensionClassifier

samples = [[float(i)] for i in range(10)]
labels = [1, 1, 1, -1, -1, -1, 1, 1, 1, -1]
model = AdaBoost(weak_learner=OneDimensionClassifier, n_weak_learner=3).fit(samples, labels)
print(model.predict([2.0]))
```

## API

::: toyml.ensemble.adaboost
