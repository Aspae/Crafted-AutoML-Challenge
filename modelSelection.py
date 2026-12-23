"""
Model selection step of the AutoML pipeline.

Given a problem type and the (already preprocessed) train / validation sets, this module:
    1. builds a list of candidate models, each wrapped in a Pipeline,
    2. tunes the hyperparameters of each candidate with a cross-validated random search,
    3. compares the tuned candidates on the validation set,
    4. refits the winner on train + validation and returns it with a report.

Expected data format:
    - X: np.ndarray or SciPy sparse matrix
    - y: 1-D labels for Regression / Binary / Multi_class (no one-hot),
         2-D indicator matrix (n_samples, n_labels) for Multi_label
"""
import os
import time
import warnings

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
from scipy.sparse import issparse, vstack as sparse_vstack
from scipy.stats import loguniform, randint
from sklearn.base import clone
from sklearn.ensemble import (RandomForestRegressor, RandomForestClassifier, ExtraTreesRegressor, ExtraTreesClassifier, HistGradientBoostingRegressor, HistGradientBoostingClassifier)
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.linear_model import Ridge, Lasso, LogisticRegression
from sklearn.metrics import get_scorer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, ParameterSampler, RandomizedSearchCV, StratifiedKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MaxAbsScaler
from tqdm import tqdm

from classesProblems import Classes
from const import rand_state, verbose, EVAL_METRICS

TIME_BUDGET = int(os.environ.get('AUTOML_TIME_BUDGET', 7200))
N_JOBS = int(os.environ.get('AUTOML_N_JOBS', 16))
N_TRIALS = int(os.environ.get('AUTOML_N_TRIALS', 20))

SHOW_PROGRESS = os.environ.get('AUTOML_PROGRESS', '1') != '0'

CV_FOLDS = 5
N_TREES = 300

TIME_MARGIN = 0.6

SCORING = {problem: metrics[0] for problem, metrics in EVAL_METRICS.items()}


def _cfg(name, model, param_grid, scale=True, impute=True, dense_only=False, tfidf=False):
    """
    Describe one candidate model.

    :param name: Name of the model, used in warnings and in the final report.
    :param model: Unfitted scikit-learn estimator.
    :param param_grid: Hyperparameter search space, as {"model__<param>": list or SciPy distribution}.
                       A list is sampled uniformly, a SciPy distribution (loguniform, randint...) is
                       sampled continuously, so every trial tests a new value.
    :param scale: Put a scaler before the model (linear models).
    :param impute: Put a median imputer before the model.
    :param dense_only: Drop the model when the data is sparse.
    :param tfidf: Put a TF-IDF transform before the model (sparse count data only).
    """
    return {
        "name": name,
        "model": model,
        "param_grid": param_grid,
        "scale": scale,
        "impute": impute,
        "dense_only": dense_only,
        "tfidf": tfidf
    }

def _hgb_space(classifier):
    """
    Hyperparameter search space of the HistGradientBoosting models.

    :param classifier: True for the classifier (adds class_weight), False for the regressor.
    :return: Dictionary {"model__<param>": list or SciPy distribution}.
    """
    space = {
        "model__learning_rate": loguniform(0.05, 0.3),
        "model__max_leaf_nodes": randint(8, 128),
        "model__min_samples_leaf": randint(5, 60),
        "model__l2_regularization": loguniform(1e-3, 10.0),
    }
    if classifier:
        space["model__class_weight"] = [None, "balanced"]
    return space

def _forest_space(classifier, class_weights):
    """
    Hyperparameter search space of the RandomForest and ExtraTrees models.

    :param classifier: True for classifiers (adds class_weight), False for regressors.
    :param class_weights: Values of class_weight to try (ignored for regressors).
    :return: Dictionary {"model__<param>": list or SciPy distribution}.
    """
    space = {
        "model__max_depth": [10, 20, 30, None],
        "model__max_features": ["sqrt", "log2"] if classifier else ["sqrt", "log2", 0.5],
        "model__min_samples_leaf": randint(1, 11),
        "model__min_samples_split": randint(2, 21),
    }
    if classifier:
        space["model__class_weight"] = class_weights
    return space

def _hgb(cls):
    """
    Build a HistGradientBoosting model with early stopping: the number of iterations
    (300 at most) is decided by the validation loss and not by the search.

    :param cls: HistGradientBoostingClassifier or HistGradientBoostingRegressor.
    :return: Unfitted model.
    """
    return cls(max_iter=300, early_stopping=True, n_iter_no_change=10, random_state=rand_state)

def get_model_configs(typeProblem, sparse=False, tfidf=False):
    """
    Build the list of candidate models for a type of problem.

    Candidates are ordered from the fastest to the slowest: if the time budget runs out,
    the slow ones at the end are the ones skipped (see training).

    :param typeProblem: Type of problem (Classes enum).
    :param sparse: True if the training data is a sparse matrix (no imputer, MaxAbsScaler,
                   dense-only models removed).
    :param tfidf: True if the data is sparse AND non-negative : adds TF-IDF + LinearSVC.
    :return: List of {"name", "model" (a Pipeline), "param_grid"} dictionaries.
    """
    if typeProblem == Classes.Regression:
        specs = [
            _cfg("Ridge", Ridge(random_state=rand_state), {"model__alpha": loguniform(1e-3, 1e3)}),
            _cfg("Lasso", Lasso(max_iter=5000, random_state=rand_state), {"model__alpha": loguniform(1e-4, 10.0)}),
            _cfg("Hist Gradient Boosting Regressor", _hgb(HistGradientBoostingRegressor), _hgb_space(False), scale=False, impute=False, dense_only=True),
            _cfg("Extra Trees Regressor", ExtraTreesRegressor(n_estimators=N_TREES, random_state=rand_state), _forest_space(False, None), scale=False),
            _cfg("Random Forest Regressor", RandomForestRegressor(n_estimators=N_TREES, random_state=rand_state), _forest_space(False, None), scale=False),
        ]
    elif typeProblem in (Classes.Binary, Classes.Multi_class):
        specs = [
            _cfg("Logistic Regression", LogisticRegression(max_iter=1000, random_state=rand_state), {
                "model__C": loguniform(1e-3, 1e3),
                "model__class_weight": [None, "balanced"]
            }),
            _cfg("Hist Gradient Boosting Classifier", _hgb(HistGradientBoostingClassifier), _hgb_space(True), scale=False, impute=False, dense_only=True),
            _cfg("Extra Trees Classifier", ExtraTreesClassifier(n_estimators=N_TREES, random_state=rand_state), _forest_space(True, [None, "balanced"]), scale=False),
            _cfg("Random Forest Classifier", RandomForestClassifier(n_estimators=N_TREES, random_state=rand_state), _forest_space(True, [None, "balanced", "balanced_subsample"]), scale=False),
        ]
        if tfidf:
            specs.insert(0, _cfg("TFIDF + LinearSVC", LinearSVC(random_state=rand_state), {"model__C": loguniform(0.05, 5.0)}, scale=False, impute=False, tfidf=True))
    elif typeProblem == Classes.Multi_label:
        specs = [
            _cfg("OneVsRest Logistic Regression", OneVsRestClassifier(LogisticRegression(max_iter=1000, random_state=rand_state)), {
                "model__estimator__C": loguniform(1e-3, 1e3),
                "model__estimator__class_weight": [None, "balanced"]
            }),
            _cfg("Extra Trees Classifier", ExtraTreesClassifier(n_estimators=N_TREES, random_state=rand_state), _forest_space(True, [None, "balanced"]), scale=False),
            _cfg("Random Forest Classifier", RandomForestClassifier(n_estimators=N_TREES, random_state=rand_state), _forest_space(True, [None, "balanced", "balanced_subsample"]), scale=False),
        ]
        if tfidf:
            specs.insert(0, _cfg("TFIDF + OneVsRest LinearSVC", OneVsRestClassifier(LinearSVC(random_state=rand_state)), {"model__estimator__C": loguniform(0.05, 5.0)}, scale=False, impute=False, tfidf=True))
    else:
        raise ValueError(f"Unknown type of problem : {typeProblem}.")

    configs = []
    for cfg in specs:
        if sparse and cfg["dense_only"]:
            continue
        steps = []
        if cfg["impute"] and not sparse:
            steps.append(("imputer", SimpleImputer(strategy="median")))
        if cfg["tfidf"]:
            steps.append(("tfidf", TfidfTransformer(sublinear_tf=True)))
        if cfg["scale"]:
            steps.append(("scaler", MaxAbsScaler() if sparse else StandardScaler()))
        steps.append(("model", cfg["model"]))
        configs.append({"name": cfg["name"], "model": Pipeline(steps), "param_grid": cfg["param_grid"]})
    return configs

def get_cv(typeProblem):
    """
    Build the cross-validation splitter used by the hyperparameter search.

    Shuffling with a fixed seed keeps the folds identical from one run to the next.

    :param typeProblem: Type of problem (Classes enum).
    :return: StratifiedKFold for classification (keeps class proportions in every fold),
             kfold for regression and multi-label.
    """
    if typeProblem in (Classes.Binary, Classes.Multi_class):
        return StratifiedKFold(CV_FOLDS, shuffle=True, random_state=rand_state)
    return KFold(CV_FOLDS, shuffle=True, random_state=rand_state)

def train_model(name, model, param_grid, X_train, y_train, scoring, cv, time_left):
    """
    Tune the hyperparameters of one candidate with a cross-validated random search.

    The number of trials adapts to the time left: one fit is timed first, then n_iter is chosen so
    that n_iter x CV_FOLDS fits, spread on N_JOBS cores, fit in `time_left` (between 3 and N_TRIALS).

    :param time_left: Seconds this model may spend on its search.
    :return: {"name", "estimator", "cv_score", "best_params"} or None if the model failed.
    """
    try:
        t0 = time.time()
        probe = next(iter(ParameterSampler(param_grid, 1, random_state=rand_state)))
        clone(model).set_params(**probe).fit(X_train, y_train)
        t_fit = max(time.time() - t0, 1e-3)
        n_iter = int(min(N_TRIALS, max(3, time_left * N_JOBS / (CV_FOLDS * t_fit))))

        print()
        search = RandomizedSearchCV(
            model,
            param_grid,
            n_iter=n_iter,
            cv=cv,
            scoring=scoring,
            n_jobs=N_JOBS,
            random_state=rand_state,
            verbose=verbose
        )
        search.fit(X_train, y_train)
    except Exception as exc:
        warnings.warn(f"[{name}] training failure : {exc}.")
        return None

    return {
        "name": name,
        "estimator": search.best_estimator_,
        "cv_score": search.best_score_,
        "best_params": search.best_params_
    }

def training(models, X_train, y_train, scoring, cv, deadline):
    """
    Run train_model on every candidate. The time left before `deadline` is shared equally between
    the models still to train (a fast model leaves its unused time to the next ones).

    :return: List of train_model results, without the skipped / failed models.
    """
    trained_models = []
    with tqdm(total=len(models), unit="model", disable=not SHOW_PROGRESS) as pbar:
        for i, cfg in enumerate(models):
            pbar.set_description(f"Tuning {cfg['name']}")
            time_left = (deadline - time.time()) / (len(models) - i)
            if i > 0 >= time_left:
                warnings.warn(f"[{cfg['name']}] ignored : time budget exceeded.")
            else:
                result = train_model(cfg["name"], cfg["model"], cfg["param_grid"], X_train, y_train,
                                     scoring, cv, max(time_left, 0))
                if result is not None:
                    trained_models.append(result)
                    pbar.set_postfix(last=result["name"], cv=f"{result['cv_score']:.4f}")
            pbar.update(1)

    return trained_models

def launch_training(typeProblem: Classes, X_train, y_train, deadline):
    """
    Build the candidates matching the problem and the data, then train them all.

    TF-IDF candidates are added when the data is sparse and non-negative (word counts).

    :param typeProblem: Type of problem (Classes enum).
    :param X_train: Training features.
    :param y_train: Training targets.
    :param deadline: Timestamp (time.time()) at which the whole search phase must be over.
    :return: List of train_model results.
    """
    sparse = issparse(X_train)
    tfidf = sparse and X_train.min() >= 0
    configs = get_model_configs(typeProblem, sparse=sparse, tfidf=tfidf)

    return training(configs, X_train, y_train, SCORING[typeProblem], get_cv(typeProblem), deadline)

def eval_model(model, X, y, metrics):
    """
    Score one fitted model on a dataset.

    :param model: Fitted estimator.
    :param X: Features to evaluate on.
    :param y: True targets.
    :param metrics: Names of the scikit-learn metrics to compute.
    :return: {metric name: score}, with higher = better for every metric.
    """
    return {metric: float(get_scorer(metric)(model, X, y)) for metric in metrics}

def _stack(a, b):
    """
    Concatenate two sets of rows (e.g. X_train and X_val), sparse or dense.

    :param a: First array or sparse matrix.
    :param b: Second array or sparse matrix.
    :return: CSR matrix if any input is sparse, otherwise a NumPy array.
    """
    if issparse(a) or issparse(b):
        return sparse_vstack([a,b]).tocsr()
    return np.concatenate([a,b], axis=0)

def best_model(typeProblem, X_train, X_val, y_train, y_val):
    """
    Train and compare all candidates, then refit the best one on train + validation.

    The hyperparameter search may use TIME_MARGIN of the time budget; the rest is kept for the
    evaluation and the final refits. The validation set is never seen by the search.

    :param typeProblem: Type of problem (Classes enum).
    :param X_train: Training features.
    :param X_val: Validation features.
    :param y_train: Training targets.
    :param y_val: Validation targets.
    :return: (final_model, report). final_model is the winner refitted on train + validation.
             report is the list of models sorted from best to worst, with their name,
             cv_score, best_params and val_scores (for automl.eval()).
    """
    deadline = time.time() + TIME_BUDGET * TIME_MARGIN

    trained_models = launch_training(typeProblem, X_train, y_train, deadline)
    if not trained_models:
        raise RuntimeError("No model could be trained.")

    for entry in trained_models:
        entry["val_scores"] = eval_model(entry["estimator"], X_val, y_val, EVAL_METRICS[typeProblem])

    main_metric = SCORING[typeProblem]
    ranking = sorted(trained_models, key=lambda e: e["val_scores"][main_metric], reverse=True)

    final_model = clone(ranking[0]["estimator"])
    final_model.fit(_stack(X_train, X_val), np.concatenate([y_train, y_val], axis=0))

    report = [{k: v for k, v in entry.items() if k != "estimator"} for entry in ranking]
    return final_model, report