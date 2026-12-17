"""Causal forests with school-level sampling, following grf (Athey et al., 2019).

Athey and Wager (2019) use the R package grf. Two of its features matter for
their results and are not available in econml as of version 0.17:

* **Cluster sampling.** Each grf tree is grown on a random half of the
  *schools*, with at most ``samples_per_cluster`` students drawn from each, and
  a student's out-of-bag prediction only uses trees that did not draw their
  school. econml's forests sample individual students.
* **Cluster-robust inference.** grf averages doubly robust scores within each
  school and computes standard errors across schools. econml treats students as
  independent.

This module rebuilds both on top of econml's single trees. Each tree is fit
as a one-tree econml forest on its own draw of schools; trees are then
combined exactly as econml (and grf) combine them, by averaging each tree's
local moment terms and solving once (see ``ClusterForest._solve``).
"""

from dataclasses import dataclass
from math import ceil, sqrt

import numpy as np
import pandas as pd
import statsmodels.api as sm
from econml.grf import CausalForest, RegressionForest
from joblib import Parallel, delayed

# grf's defaults, used unless stated otherwise.
GRF_DEFAULTS = {
    "n_trees": 2000,
    "sample_fraction": 0.5,  # share of schools drawn for each tree
    "min_node_size": 5,
    "honest": True,  # half of each draw picks splits, the other half estimates
    "imbalance_tolerance": 0.45,  # econml's version of grf's alpha = 0.05
}
# Athey and Wager (2019), Section 3.2: at most 50 students per school per tree.
SAMPLES_PER_SCHOOL = 50


def grf_mtry(n_features):
    """grf's default number of variables tried at each split."""
    return min(ceil(sqrt(n_features) + 20), n_features)


class ClusterForest:
    """A regression or causal forest grown on random halves of the schools.

    Parameters
    ----------
    kind : {"regression", "causal"}
        ``"regression"`` estimates E[y | X]. ``"causal"`` estimates the
        treatment effect tau(X) from the local moment
        E[(y - tau(X) t - b(X)) (t, 1)' | X] = 0, which is grf's causal forest
        when ``y`` and ``t`` are the centered outcome and treatment.
    n_trees, sample_fraction, min_node_size, honest : see ``GRF_DEFAULTS``.
    samples_per_school : int or None
        Students drawn from each sampled school, without replacement. Schools
        with fewer students contribute all of them. ``None`` uses everyone.
    mtry : int or None
        Variables tried at each split; ``None`` uses ``grf_mtry``.
    n_jobs : int
        Parallel jobs for fitting and prediction.
    random_state : int
        Seed; the same seed gives the same forest.
    """

    def __init__(
        self,
        kind="causal",
        n_trees=GRF_DEFAULTS["n_trees"],
        sample_fraction=GRF_DEFAULTS["sample_fraction"],
        samples_per_school=SAMPLES_PER_SCHOOL,
        min_node_size=GRF_DEFAULTS["min_node_size"],
        honest=GRF_DEFAULTS["honest"],
        mtry=None,
        n_jobs=-1,
        random_state=0,
    ):
        if kind not in ("regression", "causal"):
            raise ValueError("kind must be 'regression' or 'causal'.")
        self.kind = kind
        self.n_trees = n_trees
        self.sample_fraction = sample_fraction
        self.samples_per_school = samples_per_school
        self.min_node_size = min_node_size
        self.honest = honest
        self.mtry = mtry
        self.n_jobs = n_jobs
        self.random_state = random_state

    # ----------------------------------------------------------------- fitting
    def fit(self, X, y, clusters, treatment=None):
        """Grow the forest.

        Parameters
        ----------
        X : array-like, shape (n, p)
        y : array-like, shape (n,)
            Outcome (for a causal forest, usually Y minus its prediction).
        clusters : array-like, shape (n,)
            School of each student.
        treatment : array-like, shape (n,), optional
            Required for a causal forest (usually W minus its prediction).
        """
        if self.kind == "causal" and treatment is None:
            raise ValueError("A causal forest needs a treatment.")
        self.feature_names_ = list(X.columns) if hasattr(X, "columns") else None
        self.X_ = np.asarray(X, dtype=float)
        self.y_ = np.asarray(y, dtype=float)
        self.t_ = None if treatment is None else np.asarray(treatment, dtype=float)
        self.school_codes_, self.schools_ = pd.factorize(np.asarray(clusters))
        self.row_order_, self.school_bounds_ = group_rows(self.school_codes_)

        settings = {
            "kind": self.kind,
            "sample_fraction": self.sample_fraction,
            "samples_per_school": self.samples_per_school,
            "min_node_size": self.min_node_size,
            "honest": self.honest,
            "mtry": self.mtry or grf_mtry(self.X_.shape[1]),
        }
        seeds = np.random.SeedSequence(self.random_state).generate_state(self.n_trees)
        fitted = Parallel(n_jobs=self.n_jobs)(
            delayed(_fit_one_tree)(
                int(seed),
                self.X_,
                self.y_,
                self.t_,
                self.row_order_,
                self.school_bounds_,
                settings,
            )
            for seed in seeds
        )
        self.trees_, self.in_bag_ = zip(*fitted)
        self.in_bag_ = np.array(self.in_bag_)  # (n_trees, n_schools) booleans
        return self

    def draw(self, rng):
        """One tree's sample: rows used and which schools were drawn."""
        return draw_sample(
            rng,
            self.row_order_,
            self.school_bounds_,
            self.sample_fraction,
            self.samples_per_school,
        )

    # -------------------------------------------------------------- predicting
    def _sum_moments(self, X, tree_ids, rows_mask):
        """Sum each tree's local moment terms over the given trees.

        ``rows_mask[k]`` says which rows of ``X`` tree ``tree_ids[k]`` may
        predict for. Returns the summed alpha, jacobian and tree counts.
        """
        alpha = jac = None
        counts = np.zeros(len(X))
        for k, t in enumerate(tree_ids):
            use = rows_mask[k]
            if not use.any():
                continue
            a, j = self.trees_[t].predict_alpha_and_jac(X[use], parallel=False)
            if alpha is None:
                alpha = np.zeros((len(X), a.shape[1]))
                jac = np.zeros((len(X), a.shape[1], a.shape[1]))
            alpha[use] += a
            jac[use] += j
            counts[use] += 1
        return alpha, jac, counts

    def _combine(self, X, masks):
        """Run ``_sum_moments`` in parallel chunks and solve once per row."""
        chunks = np.array_split(np.arange(self.n_trees), max(1, abs(self.n_jobs) * 4))
        parts = Parallel(n_jobs=self.n_jobs, prefer="threads")(
            delayed(self._sum_moments)(X, chunk, masks(chunk)) for chunk in chunks
        )
        parts = [p for p in parts if p[0] is not None]
        alpha = sum(p[0] for p in parts)
        jac = sum(p[1] for p in parts)
        counts = sum(p[2] for p in parts)
        return self._solve(alpha, jac, counts)

    @staticmethod
    def _solve(alpha, jac, counts):
        """Turn averaged moment terms into estimates, as econml does.

        The estimate solves jac(x) theta = alpha(x); the first element of theta
        is the prediction (the treatment effect, or the regression mean).
        Rows with no eligible trees get NaN.
        """
        ok = counts > 0
        estimate = np.full(len(counts), np.nan)
        theta = np.einsum("ijk,ik->ij", np.linalg.pinv(jac[ok]), alpha[ok])
        estimate[ok] = theta[:, 0]
        return estimate

    def oob_predict(self):
        """Predictions for the training students, using only trees that did
        not draw the student's school (grf's out-of-bag rule with clusters)."""
        codes = self.school_codes_

        def masks(chunk):
            return [~self.in_bag_[t][codes] for t in chunk]

        return self._combine(self.X_, masks)

    def predict(self, X):
        """Predictions for new data, using all trees."""
        X = np.asarray(X, dtype=float)
        everyone = np.ones(len(X), dtype=bool)
        return self._combine(X, lambda chunk: [everyone] * len(chunk))

    # -------------------------------------------------------------- importance
    def variable_importance(self, max_depth=4, decay_exponent=2):
        """grf's variable importance: a depth-weighted share of splits.

        For each depth d = 1..max_depth, count how often each variable is
        split on across all trees and divide by the number of splits at that
        depth. Average these shares with weights d^(-decay_exponent).
        """
        p = self.X_.shape[1]
        counts = np.zeros((max_depth, p))
        for tree in self.trees_:
            structure = tree.estimators_[0].tree_
            is_split = structure.children_left != -1
            depth = _node_depths(structure.children_left, structure.children_right)
            for d in range(max_depth):
                features = structure.feature[is_split & (depth == d)]
                counts[d] += np.bincount(features, minlength=p)
        shares = counts / np.maximum(1, counts.sum(axis=1, keepdims=True))
        weights = np.arange(1, max_depth + 1, dtype=float) ** -decay_exponent
        importance = weights @ shares / weights.sum()
        index = self.feature_names_ or [f"x{i}" for i in range(p)]
        return pd.Series(importance, index=index).sort_values(ascending=False)


def group_rows(codes):
    """Group row indices by school code.

    Returns ``order`` and ``bounds``: the rows of school ``j`` are
    ``order[bounds[j]:bounds[j + 1]]``, in increasing order. Two flat arrays
    are much cheaper to send to parallel workers than a list of arrays.
    """
    codes = np.asarray(codes)
    order = np.argsort(codes, kind="stable")
    bounds = np.concatenate([[0], np.cumsum(np.bincount(codes))])
    return order, bounds


def draw_sample(rng, order, bounds, sample_fraction, samples_per_school):
    """Draw one tree's sample: a share of schools, then students within them.

    ``order`` and ``bounds`` come from ``group_rows``. Returns the row
    indices and a boolean array marking the drawn schools.
    """
    n_schools = len(bounds) - 1
    n_drawn = max(1, round(sample_fraction * n_schools))
    drawn = rng.choice(n_schools, size=n_drawn, replace=False)
    in_bag = np.zeros(n_schools, dtype=bool)
    in_bag[drawn] = True
    if bounds[-1] == n_schools:
        # One student per group (no clustering): the drawn groups are the rows.
        return order[drawn], in_bag
    rows = []
    for j in drawn:
        school_rows = order[bounds[j] : bounds[j + 1]]
        if samples_per_school is not None:
            size = min(len(school_rows), samples_per_school)
            school_rows = rng.choice(school_rows, size=size, replace=False)
        rows.append(school_rows)
    return np.concatenate(rows), in_bag


def _fit_one_tree(seed, X, y, t, order, bounds, settings):
    """Fit one tree, as a one-tree econml forest, on its own draw of schools."""
    rng = np.random.default_rng(seed)
    rows, in_bag = draw_sample(
        rng, order, bounds, settings["sample_fraction"], settings["samples_per_school"]
    )
    econml_settings = {
        "n_estimators": 1,
        "subforest_size": 1,
        "inference": False,
        "max_samples": 1.0,  # the draw above is this tree's subsample
        "min_samples_leaf": settings["min_node_size"],
        "min_balancedness_tol": GRF_DEFAULTS["imbalance_tolerance"],
        "max_features": settings["mtry"],
        "honest": settings["honest"],
        "n_jobs": 1,
        "random_state": seed % (2**31),
    }
    if settings["kind"] == "causal":
        tree = CausalForest(**econml_settings).fit(X[rows], t[rows], y[rows])
    else:
        tree = RegressionForest(**econml_settings).fit(X[rows], y[rows])
    return tree, in_bag


def _node_depths(children_left, children_right):
    """Depth of every node (root = 0) from the child arrays."""
    depth = np.zeros(len(children_left), dtype=int)
    for node in range(len(children_left)):  # parents come before children
        for child in (children_left[node], children_right[node]):
            if child != -1:
                depth[child] = depth[node] + 1
    return depth


# ---------------------------------------------------------------------------
# Estimates built on the forest's predictions
# ---------------------------------------------------------------------------
def select_variables(importance):
    """Keep variables whose importance is above the average importance.

    Athey and Wager keep the variables that "saw a reasonable number of
    splits" in the first forest, without giving a cutoff. Above-average
    importance is our reading of that rule.
    """
    return list(importance[importance > importance.mean()].index)


def doubly_robust_scores(y, w, y_hat, w_hat, tau_hat):
    """Augmented inverse-propensity-weighted (AIPW) scores, as in grf.

    Gamma_i = tau(X_i) + (W_i - e(X_i)) / (e(X_i) (1 - e(X_i)))
                         * (Y_i - m(X_i) - (W_i - e(X_i)) tau(X_i))

    where m is the prediction of Y and e the prediction of W. The average of
    Gamma estimates the average treatment effect; it stays consistent if
    either the outcome model or the propensity model is right.
    """
    y, w, y_hat, w_hat, tau_hat = map(np.asarray, (y, w, y_hat, w_hat, tau_hat))
    residual = y - y_hat - (w - w_hat) * tau_hat
    return tau_hat + (w - w_hat) / (w_hat * (1 - w_hat)) * residual


def average_effect(scores, clusters, subset=None):
    """Average of the scores with every school weighted equally.

    The scores are first averaged within each school; the estimate is the mean
    of the school averages and its standard error is their standard deviation
    divided by sqrt(J), J the number of schools (Athey and Wager, 2019, Sec 1.2).

    Parameters
    ----------
    subset : boolean array, optional
        Use only these students. Schools with none of them drop out.

    Returns
    -------
    (estimate, standard_error)
    """
    frame = pd.DataFrame({"score": np.asarray(scores), "school": np.asarray(clusters)})
    if subset is not None:
        frame = frame[np.asarray(subset)]
    school_means = frame.groupby("school")["score"].mean()
    n_schools = len(school_means)
    return school_means.mean(), school_means.std(ddof=1) / np.sqrt(n_schools)


def high_low_difference(scores, tau_hat, clusters):
    """Average effect above and below the median predicted effect.

    Mirrors the paper's Section 2.2: split students at the median of the
    out-of-bag predictions, estimate the average effect in each half with
    ``average_effect``, and difference them. As in the paper, the standard
    error of the difference treats the two halves as independent.
    """
    tau_hat = np.asarray(tau_hat)
    high = tau_hat > np.median(tau_hat)
    est_high, se_high = average_effect(scores, clusters, subset=high)
    est_low, se_low = average_effect(scores, clusters, subset=~high)
    return pd.DataFrame(
        {
            "estimate": [est_high, est_low, est_high - est_low],
            "std_error": [se_high, se_low, np.hypot(se_high, se_low)],
        },
        index=["above median", "below median", "difference"],
    )


def calibration_test(
    y, w, y_hat, w_hat, tau_hat, clusters, weight_schools_equally=True
):
    """grf's calibration test with school-clustered standard errors.

    Regress Y - m(X) on two terms, with no intercept:

        mean prediction:          (W - e(X)) * mean(tau_hat)
        differential prediction:  (W - e(X)) * (tau_hat - mean(tau_hat))

    A mean coefficient near 1 says the average prediction is right. A
    differential coefficient near 1 says the variation in predictions is
    real; one near 0 says the forest finds no heterogeneity it can back up.
    By default each school is weighted equally (each student by 1 / school
    size), matching the paper's target; ``weight_schools_equally=False``
    weights every student equally. Standard errors are clustered by school.
    """
    y, w, y_hat, w_hat, tau_hat = map(np.asarray, (y, w, y_hat, w_hat, tau_hat))
    clusters = np.asarray(clusters)
    w_centered = w - w_hat
    design = pd.DataFrame(
        {
            "mean prediction": w_centered * tau_hat.mean(),
            "differential prediction": w_centered * (tau_hat - tau_hat.mean()),
        }
    )
    if weight_schools_equally:
        school_size = pd.Series(clusters).map(pd.Series(clusters).value_counts())
        weights = 1 / school_size.to_numpy()
    else:
        weights = np.ones(len(y))
    fit = sm.WLS(y - y_hat, design, weights=weights).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(clusters)[0]}
    )
    return pd.DataFrame(
        {
            "estimate": fit.params,
            "std_error": fit.bse,
            "t": fit.tvalues,
            "p_two_sided": fit.pvalues,
        }
    )


# ---------------------------------------------------------------------------
# The paper's full procedure (Athey and Wager, 2019, Algorithm 1)
# ---------------------------------------------------------------------------
@dataclass
class CausalForestResult:
    """Everything the procedure produces, kept for the analysis that follows."""

    y_hat: np.ndarray  # out-of-bag prediction of Y
    w_hat: np.ndarray  # out-of-bag propensity score
    pilot_importance: pd.Series  # variable importance in the pilot forest
    selected: list  # variables kept for the final forest
    forest: ClusterForest  # the final causal forest
    tau_hat: np.ndarray  # out-of-bag treatment-effect predictions
    scores: np.ndarray  # doubly robust scores


def causal_forest_with_selection(
    X, y, w, clusters, n_trees=GRF_DEFAULTS["n_trees"], random_state=0, **options
):
    """Run the paper's procedure.

    1. Predict Y and W from X with regression forests (out-of-bag, by school).
    2. Fit a pilot causal forest on all variables.
    3. Keep the variables with above-average importance in the pilot forest.
    4. Fit the final causal forest on those variables.
    5. Compute doubly robust scores from the final predictions.

    ``options`` are passed to every ``ClusterForest`` (for example
    ``samples_per_school``).
    """
    y, w = np.asarray(y, dtype=float), np.asarray(w, dtype=float)

    def forest(kind, seed_offset):
        return ClusterForest(
            kind, n_trees=n_trees, random_state=random_state + seed_offset, **options
        )

    y_hat = forest("regression", 0).fit(X, y, clusters).oob_predict()
    w_hat = forest("regression", 1).fit(X, w, clusters).oob_predict()

    pilot = forest("causal", 2).fit(X, y - y_hat, clusters, treatment=w - w_hat)
    importance = pilot.variable_importance()
    selected = select_variables(importance)

    result = refit_final_forest(
        X,
        y,
        w,
        clusters,
        y_hat,
        w_hat,
        selected,
        n_trees=n_trees,
        random_state=random_state + 3,
        **options,
    )
    result.pilot_importance = importance
    return result


def refit_final_forest(
    X,
    y,
    w,
    clusters,
    y_hat,
    w_hat,
    selected,
    cluster_by_school=True,
    n_trees=GRF_DEFAULTS["n_trees"],
    random_state=3,
    **options,
):
    """Fit only the final causal forest (step 4), with one thing changed.

    Used for the robustness checks: the outcome and propensity predictions
    are reused, so any change in the results comes from the change itself.

    Parameters
    ----------
    y_hat, w_hat : array-like
        Predictions of Y and W. Passing the treated share for every student
        as ``w_hat`` switches off orthogonalization for the treatment, as in
        the paper's Section 3.2.
    selected : list
        Covariates used by the forest.
    cluster_by_school : bool
        ``False`` treats every student as their own cluster: trees sample
        students, and out-of-bag predictions leave out only the student
        (the paper's Section 3.1).
    random_state : int
        Seed; 3 matches the final forest of ``causal_forest_with_selection``
        with ``random_state=0``.
    """
    y, w = np.asarray(y, dtype=float), np.asarray(w, dtype=float)
    y_hat, w_hat = np.asarray(y_hat, dtype=float), np.asarray(w_hat, dtype=float)
    groups = np.asarray(clusters) if cluster_by_school else np.arange(len(y))
    forest = ClusterForest(
        "causal", n_trees=n_trees, random_state=random_state, **options
    ).fit(X[selected], y - y_hat, groups, treatment=w - w_hat)
    tau_hat = forest.oob_predict()
    scores = doubly_robust_scores(y, w, y_hat, w_hat, tau_hat)
    return CausalForestResult(
        y_hat, w_hat, None, list(selected), forest, tau_hat, scores
    )


def out_of_fold_effects(
    X,
    y,
    w,
    clusters,
    y_hat,
    w_hat,
    selected,
    n_folds=5,
    cluster_by_school=False,
    n_trees=GRF_DEFAULTS["n_trees"],
    random_state=0,
    **options,
):
    """Predicted effects for each school from a forest fit on other schools.

    Schools are split into ``n_folds`` groups. For each group, a causal
    forest is fit on the students of all other groups and predicts the
    students in the held-out group. This is the paper's Section 3.1 check:
    with ``cluster_by_school=False``, the forest ignores schools inside the
    training data, but its predictions are still judged on unseen schools.
    """
    y, w = np.asarray(y, dtype=float), np.asarray(w, dtype=float)
    y_hat, w_hat = np.asarray(y_hat, dtype=float), np.asarray(w_hat, dtype=float)
    clusters = np.asarray(clusters)
    schools = np.unique(clusters)
    rng = np.random.default_rng(random_state)
    fold_of_school = dict(
        zip(rng.permutation(schools), np.arange(len(schools)) % n_folds)
    )
    fold = np.array([fold_of_school[c] for c in clusters])
    X_selected = X[selected].reset_index(drop=True)
    tau_hat = np.full(len(y), np.nan)
    for k in range(n_folds):
        train, test = fold != k, fold == k
        groups = clusters[train] if cluster_by_school else np.arange(train.sum())
        forest = ClusterForest(
            "causal", n_trees=n_trees, random_state=random_state + k + 1, **options
        ).fit(
            X_selected[train],
            (y - y_hat)[train],
            groups,
            treatment=(w - w_hat)[train],
        )
        tau_hat[test] = forest.predict(X_selected[test])
    return tau_hat
