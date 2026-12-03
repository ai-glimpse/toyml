# AdaBoost

## Algorithm

AdaBoost trains weak classifiers in sequence, increasing the weight of observations
that previous classifiers misclassified. Predictions combine the classifiers' votes,
weighted by their training errors. ToyML includes a one-dimensional threshold classifier
as a simple weak learner.

The implementation separates the fit lifecycle from the boosting loop:

1. Validate the training data and initialize uniform sample weights.
2. Fit a weak learner and compute its weighted misclassification rate, `error`.
3. Stop for a perfect or ineffective learner; otherwise assign
   `alpha = (log(1 - error) - log(error)) / 2`.
4. Multiply each sample weight by `exp(-alpha * label * prediction)` and normalize.
5. Predict by the sign of the weighted vote, then publish the completed fit result.

The difference of logarithms avoids overflowing the ratio `(1 - error) / error`.
For the sample update, substituting this alpha into the normalized exponential formula
reduces to dividing misclassified weights by `2 * error` and correctly classified weights
by `2 * (1 - error)`. This puts half the mass on each group without evaluating exponentials.
The one-dimensional learner enumerates candidate splits in O(n²) time; it favors an
explicit search over a more involved cumulative-weight implementation.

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
- A perfect learner replaces all earlier learners with a single finite vote weight of
  `1.0`, and training stops. This represents its dominating vote as the error tends to zero,
  without storing an infinite weight. Even a later perfect learner determines the prediction.
- Boosting keeps every sample weight positive. If floating-point underflow would drop a
  sample from training, `fit` raises `ValueError` and preserves the previous fitted result.
  Weights are updated only when another round will use them.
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
