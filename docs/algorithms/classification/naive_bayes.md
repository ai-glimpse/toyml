# Naive Bayes

## Algorithm

Naive Bayes combines a class prior with a likelihood for each feature, assuming
features are conditionally independent given the class. ToyML provides Gaussian
likelihoods for continuous features, multinomial likelihoods for non-negative
count features, and categorical likelihoods for discrete numeric feature values.

## Inputs and limitations

- Pass a non-empty rectangular list of finite numeric features and an equally long list of integer labels.
- Class priors are estimated from training label frequencies, with classes ordered by ascending label.
- `GaussianNaiveBayes` requires `var_smoothing >= 0` and strictly positive smoothed variances per class
  (all-constant datasets or `var_smoothing=0` with a constant or singleton class raise `ValueError`).
- `MultinomialNaiveBayes` requires `alpha >= 0` and non-negative finite feature values at both fit and predict time.
  With `alpha=0`, each class must have positive total feature count; unseen zero-count features receive `-inf` log
  probability without producing `NaN` when the query count is zero.
- `CategoricalNaiveBayes` requires `alpha >= 0`. Out-of-vocabulary feature values not seen during training contribute
  zero log-likelihood uniformly across classes, so normalized posteriors depend only on the priors and seen features.
- `predict`, `predict_proba`, and `predict_log_proba` each accept one finite sample matching the training width.
  Ties in `predict` choose the smallest class label. Normalization raises `ValueError` if every class assigns zero
  probability to the sample.
- A failed refit preserves the previous fitted result.

## Minimal example

```python
from toyml.classification import GaussianNaiveBayes

samples = [[0.0], [0.2], [4.0], [4.2]]
model = GaussianNaiveBayes().fit(samples, [0, 0, 1, 1])
print(model.predict([0.1]))
print(model.predict_proba([0.1]))
```

## API

::: toyml.classification.naive_bayes
