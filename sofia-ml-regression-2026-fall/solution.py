"""
Sofia ML Regression 2026 Fall.

Written with AI assistance Claude Opus 5.5 but approach was completley defined by Naveen Kumar.

Run from this folder, next to the competition CSV files:
    python3 solution.py
It prints 5-fold cross-validation R2, then writes Kumar_Naveen.csv.

Approach:
  1. Missing values: train on rows with no missing values. A row with gaps is
     predicted 50 times, each time filling the gaps with random observed values
     of those features, and the 50 predictions are averaged.
  2. Bulk model: a mixture of two linear regressions (a softmax gate chooses
     between them), fitted with a Huber loss with a small delta so that the
     rare, very negative targets do not pull the fit. A second, noise-weighted
     fit then down-weights the rows where the noise is large (large |x11|).
  3. Average drop: the mean residual of the bulk model is modelled as a smooth
     function of |x11| and added back, so the prediction estimates the mean,
     which is what R2 rewards.

Cross-validated R2 of the models tried (5-fold, averaged over 3 shuffles):
  LinearRegression                        0.26
  Random forest                           0.26
  HistGradientBoosting                    0.39
  Polynomial (degree 2) + Ridge           0.45
  Kernel ridge (RBF)                      0.46
  SVR (RBF)                               0.47
  Ridge with coefficients varying in x17  0.48
  10 averaged MLPs (32,), alpha=3         0.52
  10 averaged MLPs (32,), alpha=30        0.53
  Mixture of 2 linear experts             0.58
  + x11^2 and x17^2 terms                 0.59
  + Huber loss, linear-only gate          0.60
  + rows weighted by noise level in x11   0.610
  + complete-row training, averaged fills 0.618
  + bulk fit (delta 0.3) + drop by |x11|  0.626  <- final model
"""

import warnings

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

TRAIN_FILE = "fall2026_kaggle_linear_regression_challenge_train.csv"
TEST_FILE = "fall2026_kaggle_linear_regression_challenge_test.csv"
OUTPUT_FILE = "Kumar_Naveen.csv"

FEATURES = ["x" + str(i) for i in range(20)]

# NumPy 2.0 on macOS (Accelerate) prints harmless "encountered in matmul" warnings.
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)


class MixtureOfLinearExperts(BaseEstimator, RegressorMixin):
    """Two linear experts, blended by a softmax gate that depends on x.

    prediction(x) = g(x) * expert_1(x) + (1 - g(x)) * expert_2(x)

    Each expert is linear in x plus the squares of `squared_features`. The
    parameters are fitted by minimising a Huber loss plus a small L2 penalty
    with L-BFGS-B, from several random starts. A second, weighted fit uses
    row weights that fall as the noise (estimated from |x[:, noise_feature]|)
    rises.
    """

    def __init__(self, n_experts=2, alpha_gate=3e-5, alpha_expert=1e-2,
                 squared_features=(11, 17), huber_delta=0.3, noise_feature=11,
                 weight_power=0.7, n_restarts=20, random_state=0):
        self.n_experts = n_experts
        self.alpha_gate = alpha_gate
        self.alpha_expert = alpha_expert
        self.squared_features = squared_features
        self.huber_delta = huber_delta
        self.noise_feature = noise_feature
        self.weight_power = weight_power
        self.n_restarts = n_restarts
        self.random_state = random_state

    def _gate_inputs(self, x):
        # Intercept plus the raw features.
        return np.hstack([np.ones((len(x), 1)), x])

    def _expert_inputs(self, x):
        # Intercept, raw features, and the squares of the chosen features.
        columns = [np.ones((len(x), 1)), x]
        for j in self.squared_features:
            columns.append(x[:, [j]] ** 2)
        return np.hstack(columns)

    def _split(self, params, d_gate, d_expert):
        # Unpack the flat parameter vector into gate and expert weights.
        k = self.n_experts
        gate = params[: k * d_gate].reshape(k, d_gate)
        experts = params[k * d_gate:].reshape(k, d_expert)
        return gate, experts

    def _loss_and_gradient(self, params, a_gate, a_expert, y, weights):
        gate, experts = self._split(params, a_gate.shape[1], a_expert.shape[1])
        g = softmax(a_gate @ gate.T, axis=1)  # gate probabilities for each row
        e = a_expert @ experts.T              # each expert's prediction
        prediction = (g * e).sum(axis=1)
        error = prediction - y
        w = weights / weights.sum()

        # Huber loss: quadratic for small errors, linear for large ones.
        delta = self.huber_delta
        abs_error = np.abs(error)
        loss = np.sum(w * np.where(abs_error <= delta, 0.5 * error ** 2,
                                   delta * (abs_error - 0.5 * delta)))
        # L2 penalty on everything except the intercepts.
        loss += 0.5 * self.alpha_gate * np.sum(gate[:, 1:] ** 2)
        loss += 0.5 * self.alpha_expert * np.sum(experts[:, 1:] ** 2)

        # Gradient of the loss with respect to the expert and gate weights.
        d_prediction = w * np.clip(error, -delta, delta)
        d_experts = (d_prediction[:, None] * g).T @ a_expert
        d_gate = (g * (e - prediction[:, None]) * d_prediction[:, None]).T @ a_gate
        d_gate[:, 1:] += self.alpha_gate * gate[:, 1:]
        d_experts[:, 1:] += self.alpha_expert * experts[:, 1:]
        return loss, np.concatenate([d_gate.ravel(), d_experts.ravel()])

    def _fit_params(self, a_gate, a_expert, y, weights, first_start=None):
        # Optimise from several random starts (and optionally a given start)
        # and keep the solution with the lowest loss, since the loss is not convex.
        rng = np.random.default_rng(self.random_state)
        starts = [] if first_start is None else [first_start]
        for _ in range(self.n_restarts):
            starts.append(np.concatenate([
                rng.normal(0, 0.5, self.n_experts * a_gate.shape[1]),
                rng.normal(0, 0.1, self.n_experts * a_expert.shape[1]),
            ]))
        best = None
        for start in starts:
            result = minimize(self._loss_and_gradient, start, args=(a_gate, a_expert, y, weights),
                              jac=True, method="L-BFGS-B", options={"maxiter": 5000})
            if best is None or result.fun < best.fun:
                best = result
        return best.x

    def fit(self, x, y):
        a_gate = self._gate_inputs(x)
        a_expert = self._expert_inputs(x)
        self.dims_ = (a_gate.shape[1], a_expert.shape[1])

        # First fit: every row has the same weight.
        self.params_ = self._fit_params(a_gate, a_expert, y, np.ones(len(y)))

        # Second fit: model the squared residual as a smooth function of the
        # noise feature, then weight each row by 1 / (estimated variance)^power.
        noise_input = x[:, [self.noise_feature]]
        splines = SplineTransformer(n_knots=6, degree=3, extrapolation="linear").fit(noise_input)
        basis = splines.transform(noise_input)
        squared_residual = (y - self.predict(x)) ** 2
        noise_model = Ridge(alpha=1.0).fit(basis, np.log(squared_residual + 1e-4))
        variance = np.exp(noise_model.predict(basis))
        variance = np.clip(variance / np.median(variance), 0.05, 50)
        weights = 1.0 / variance ** self.weight_power

        self.params_ = self._fit_params(a_gate, a_expert, y, weights, first_start=self.params_)
        return self

    def predict(self, x):
        gate, experts = self._split(self.params_, *self.dims_)
        g = softmax(self._gate_inputs(x) @ gate.T, axis=1)
        return (g * (self._expert_inputs(x) @ experts.T)).sum(axis=1)


class AddAverageDrop(BaseEstimator, RegressorMixin):
    """Adds back the average residual of `model`, as a smooth function of |x[feature]|.

    The bulk model follows the typical points, so its residuals have a
    non-zero mean that depends on |x11|. A spline + Ridge fit of those
    residuals corrects the prediction so that it estimates the mean.
    """

    def __init__(self, model, feature=11, n_knots=5, alpha=1.0):
        self.model = model
        self.feature = feature
        self.n_knots = n_knots
        self.alpha = alpha

    def _size(self, x):
        return np.abs(x[:, [self.feature]])

    def fit(self, x, y):
        self.model_ = clone(self.model).fit(x, y)
        residual = y - self.model_.predict(x)
        self.splines_ = SplineTransformer(n_knots=self.n_knots, degree=3,
                                          extrapolation="linear").fit(self._size(x))
        self.drop_ = Ridge(alpha=self.alpha).fit(self.splines_.transform(self._size(x)), residual)
        return self

    def predict(self, x):
        drop = self.drop_.predict(self.splines_.transform(self._size(x)))
        return self.model_.predict(x) + drop


class AverageOverMissing(BaseEstimator, RegressorMixin):
    """Trains on complete rows only. Rows with gaps are averaged over random fills.

    For each row with missing values, the gaps are filled with random values
    drawn from the observed values of that feature, `n_draws` times. The model
    predicts each filled copy, and the predictions are averaged.
    """

    def __init__(self, model, n_draws=50, random_state=0):
        self.model = model
        self.n_draws = n_draws
        self.random_state = random_state

    def fit(self, x, y):
        complete = ~np.isnan(x).any(axis=1)
        self.observed_ = [x[~np.isnan(x[:, j]), j] for j in range(x.shape[1])]
        self.model_ = clone(self.model).fit(x[complete], y[complete])
        return self

    def predict(self, x):
        rng = np.random.default_rng(self.random_state)
        missing = np.isnan(x).any(axis=1)
        predictions = np.empty(len(x))
        predictions[~missing] = self.model_.predict(x[~missing])
        if missing.any():
            fills = np.repeat(x[missing][None], self.n_draws, axis=0)
            for j in range(x.shape[1]):
                gaps = np.isnan(fills[:, :, j])
                fills[:, :, j][gaps] = rng.choice(self.observed_[j], gaps.sum())
            draws = self.model_.predict(fills.reshape(-1, x.shape[1]))
            predictions[missing] = draws.reshape(self.n_draws, -1).mean(axis=0)
        return predictions


def load_data():
    """Read the train and test CSV files into NumPy arrays."""
    train = np.genfromtxt(TRAIN_FILE, delimiter=",", names=True)
    test = np.genfromtxt(TEST_FILE, delimiter=",", names=True)

    x_train = np.column_stack([train[name] for name in FEATURES])
    y_train = train["target"]
    x_test = np.column_stack([test[name] for name in FEATURES])
    test_ids = test["Id"].astype(int)
    return x_train, y_train, x_test, test_ids


def make_model():
    """Build the full model: missing-value handling, bulk fit, then average drop."""
    pipeline = make_pipeline(StandardScaler(), MixtureOfLinearExperts())
    bulk = TransformedTargetRegressor(regressor=pipeline, transformer=StandardScaler())
    return AverageOverMissing(AddAverageDrop(bulk))


def main():
    x_train, y_train, x_test, test_ids = load_data()
    print("Train:", x_train.shape, "Test:", x_test.shape)
    print("Missing values - train:", int(np.isnan(x_train).sum()),
          "test:", int(np.isnan(x_test).sum()))

    model = make_model()

    # Estimate the score on unseen data with 5-fold cross-validation.
    folds = KFold(n_splits=5, shuffle=True, random_state=0)
    scores = cross_val_score(model, x_train, y_train, cv=folds, scoring="r2")
    print("Cross-validation R2 per fold:", np.round(scores, 4))
    print("Mean cross-validation R2:", round(scores.mean(), 4))

    # Train on all training rows, then predict the test set.
    model.fit(x_train, y_train)
    print("R2 on training data:", round(model.score(x_train, y_train), 4))

    predictions = model.predict(x_test)
    output = np.column_stack([test_ids, predictions])
    np.savetxt(OUTPUT_FILE, output, delimiter=",", header="Id,target",
               comments="", fmt=["%d", "%.6f"])
    print("Saved", OUTPUT_FILE, "with", len(predictions), "predictions")


if __name__ == "__main__":
    main()
