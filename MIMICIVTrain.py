# ==============================================
# Stephan Mabry
# Project: Neuro, Fuzzy, and NeuroFuzzy Models
#          for ICU Mortality Prediction on MIMIC IV v3.1
#
# This version is wired to the flattened cohort:
#   mimic_iv_icustay_first24h.csv
#
# Features:
#   - Uses numeric columns only, and drops obvious label-leakage columns.
#   - Stratified train/val/test split.
#   - Train + val + test metrics for all three model families.
#   - metrics_summary.csv with per-model, per-split metrics.
#   - SHAP explainability for Neuro and NeuroFuzzy with robust handling.
#   - Training loss curve plot for Neuro and NeuroFuzzy MLPs.
#   - Learning curve (epoch-wise train/val AUC) for Neuro and NeuroFuzzy MLPs.
#   - Model persistence via joblib (Neuro, NeuroFuzzy, scaler).
#   - Two run modes controlled by env var NF_RUN_MODE:
#       "full"    -> train + save + plots + SHAP   (DEFAULT)
#       "explain" -> load saved models, only plots + SHAP
# ==============================================

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, cast

import joblib
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from numpy.typing import NDArray
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    auc,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


# ==============================================
# Configuration
# ==============================================


@dataclass
class PathsConfig:
    data_csv: str
    output_dir: str


@dataclass
class ExperimentConfig:
    label_col: str
    feature_cols: Optional[List[str]]
    fuzzy_features: List[str]
    test_size: float
    val_size: float
    random_state: int
    positive_label: int


@dataclass
class MLPConfig:
    hidden_layer_sizes: Tuple[int, ...]
    max_iter: int          # used as "n_epochs" in our warm_start loop
    alpha: float
    learning_rate_init: float


@dataclass
class FuzzyVariableConfig:
    name: str
    universe_min: float
    universe_max: float
    terms: Dict[str, Tuple[float, float, float]]


@dataclass
class FuzzyModelConfig:
    variables: List[FuzzyVariableConfig]
    rules: List[Tuple[Dict[str, str], float]]
    threshold: float


@dataclass
class NeuroFuzzyConfig:
    fuzzy_variables: List[FuzzyVariableConfig]
    mlp_config: MLPConfig


@dataclass
class RunConfig:
    """
    Controls what the script does:
      mode = "full"       -> train models, save them, run plots + SHAP
      mode = "explain"    -> load saved models and only run plots + SHAP
    """
    mode: str = "full"          # "full" or "explain"
    save_models: bool = True
    run_shap: bool = True
    run_plots: bool = True


ArrayLike = NDArray[np.float64]
IntArrayLike = NDArray[np.int64]


# ==============================================
# Dependency helpers
# ==============================================


def import_with_hint(module: str, pip_name: Optional[str] = None) -> Any:
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        install_name = pip_name if pip_name is not None else module
        raise ImportError(
            f"Module '{module}' is required but not installed. "
            f"Install it with 'pip install {install_name}'."
        ) from exc


def get_fuzzy_module() -> Any:
    return import_with_hint("skfuzzy", "scikit-fuzzy")


def check_dependencies() -> None:
    required = [
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("sklearn", "scikit-learn"),
        ("matplotlib", "matplotlib"),
        ("skfuzzy", "scikit-fuzzy"),
        ("shap", "shap"),
        ("joblib", "joblib"),
    ]

    missing: List[str] = []
    for module_name, pip_name in required:
        try:
            importlib.import_module(module_name)
        except ImportError:
            missing.append(pip_name)

    if len(missing) > 0:
        cmd = "pip install " + " ".join(missing)
        raise ImportError(
            "Missing required packages for this project.\n"
            f"Run the following command in your environment:\n{cmd}"
        )


# ==============================================
# Data loading and splitting
# ==============================================


def load_mimic_cohort(
    config: PathsConfig,
    exp_config: ExperimentConfig,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Load preprocessed MIMIC IV cohort CSV and return X, y.

    Behavior when feature_cols is None:
      - Drop label column.
      - Keep only numeric columns as features.
      - Drop any rows with NaNs in y or X.
      - Drop obvious label-leakage columns such as hospital_expire_flag and los.
    """
    df: pd.DataFrame = pd.read_csv(config.data_csv)
    print(f"Loaded dataset from '{config.data_csv}' with shape {df.shape}")

    if exp_config.label_col not in df.columns:
        raise ValueError(f"Label column '{exp_config.label_col}' not found in dataset")

    y_array: IntArrayLike = df[exp_config.label_col].to_numpy(dtype=np.int64)
    y: pd.Series = pd.Series(y_array, name=exp_config.label_col)

    if exp_config.feature_cols is not None:
        missing_features: List[str] = [c for c in exp_config.feature_cols if c not in df.columns]
        if len(missing_features) > 0:
            raise ValueError(f"Missing feature columns in dataset: {missing_features}")
        X = df[exp_config.feature_cols].copy()
        print(f"Using explicitly specified feature columns ({len(X.columns)})")
    else:
        candidate = df.drop(columns=[exp_config.label_col])
        X = candidate.select_dtypes(include=[np.number]).copy()
        print(f"Using numeric feature columns only ({len(X.columns)}):")
        print(list(X.columns))

    leakage_cols = [
        "hospital_expire_flag",
        "los",
    ]
    drop_cols = [c for c in leakage_cols if c in X.columns]
    if drop_cols:
        print(f"Dropping potential leakage columns from features: {drop_cols}")
        X = X.drop(columns=drop_cols)

    mask_valid = (~y.isna()) & (~X.isna().any(axis=1))
    n_before = len(df)
    X = X.loc[mask_valid]
    y = y.loc[mask_valid]
    n_after = len(X)
    if n_after < n_before:
        print(f"Dropped {n_before - n_after} rows due to NaNs in label or numeric features")
    print(f"Final usable dataset size: {n_after}")

    return X, y


def train_val_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float,
    val_size: float,
    random_state: int,
    positive_label: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """
    Stratified train, validation, and test split.
    """
    print("Performing stratified train/val/test splits...")
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    relative_val_size: float = val_size / (1.0 - test_size)

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=relative_val_size,
        stratify=y_train_val,
        random_state=random_state,
    )

    for split_name, y_split in [
        ("train", y_train),
        ("val", y_val),
        ("test", y_test),
    ]:
        counts = y_split.value_counts(dropna=False).to_dict()
        print(f"{split_name} split size: {len(y_split)}, class counts: {counts}")

    if len(np.unique(y_train)) < 2 or len(np.unique(y_val)) < 2 or len(np.unique(y_test)) < 2:
        raise ValueError("One of the splits does not contain both classes. Adjust split sizes or cohort.")

    return X_train, X_val, X_test, y_train, y_val, y_test


def standardize_features(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, StandardScaler]:
    """
    Standardize features using statistics from the training set.
    """
    scaler: StandardScaler = StandardScaler()
    X_train_scaled_array: ArrayLike = scaler.fit_transform(X_train.to_numpy(dtype=float))
    X_val_scaled_array: ArrayLike = scaler.transform(X_val.to_numpy(dtype=float))
    X_test_scaled_array: ArrayLike = scaler.transform(X_test.to_numpy(dtype=float))

    X_train_scaled = pd.DataFrame(X_train_scaled_array, columns=X_train.columns, index=X_train.index)
    X_val_scaled = pd.DataFrame(X_val_scaled_array, columns=X_val.columns, index=X_val.index)
    X_test_scaled = pd.DataFrame(X_test_scaled_array, columns=X_test.columns, index=X_test.index)

    print(f"Standardized features. Train shape: {X_train_scaled.shape}")
    return X_train_scaled, X_val_scaled, X_test_scaled, scaler


# ==============================================
# Base model interface
# ==============================================


class BaseRiskModel:
    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        raise NotImplementedError

    def predict_proba(self, X: pd.DataFrame) -> ArrayLike:
        raise NotImplementedError

    def predict(self, X: pd.DataFrame) -> IntArrayLike:
        proba: ArrayLike = self.predict_proba(X)
        return cast(IntArrayLike, (proba[:, 1] >= 0.5).astype(int))


# ==============================================
# Neuro model (MLP on standardized features)
# ==============================================


class NeuroMLPModel(BaseRiskModel):
    def __init__(self, mlp_config: MLPConfig, random_state: int) -> None:
        self.config: MLPConfig = mlp_config
        self.random_state: int = random_state
        self.model: Optional[MLPClassifier] = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """
        Simple fit used in explain-only mode.
        In full mode, we use a custom training loop with warm_start instead.
        """
        clf = MLPClassifier(
            hidden_layer_sizes=self.config.hidden_layer_sizes,
            max_iter=self.config.max_iter,
            alpha=self.config.alpha,
            learning_rate_init=self.config.learning_rate_init,
            random_state=self.random_state,
        )
        self.model = clf

        X_array: ArrayLike = X.to_numpy(dtype=float)
        y_array: IntArrayLike = y.to_numpy(dtype=np.int64)

        clf.fit(X_array, y_array)

    def predict_proba(self, X: pd.DataFrame) -> ArrayLike:
        if self.model is None:
            raise RuntimeError("NeuroMLPModel must be fitted before calling predict_proba")
        proba = self.model.predict_proba(X.to_numpy(dtype=float))
        return cast(ArrayLike, proba)


# ==============================================
# Fuzzy model (Mamdani style risk score)
# ==============================================


class FuzzyVariable:
    def __init__(self, config: FuzzyVariableConfig) -> None:
        self.name: str = config.name
        self.universe: ArrayLike = np.linspace(config.universe_min, config.universe_max, 1000)
        self.terms: Dict[str, ArrayLike] = {}
        self.term_params: Dict[str, Tuple[float, float, float]] = config.terms

        fuzz_mod = get_fuzzy_module()

        for term_name, (a, b, c) in config.terms.items():
            self.terms[term_name] = fuzz_mod.trimf(self.universe, [a, b, c])

    def membership(self, term: str, value: float) -> float:
        if term not in self.terms:
            raise ValueError(f"Unknown term '{term}' for fuzzy variable '{self.name}'")
        mu_array: ArrayLike = self.terms[term]
        return float(np.interp(value, self.universe, mu_array))


class FuzzyRiskModel(BaseRiskModel):
    """
    Rules are tuples of:
        ({variable_name: term_name, ...}, rule_weight)
    Each rule contributes rule_weight * min(memberships).
    """

    def __init__(self, config: FuzzyModelConfig) -> None:
        self.variables: Dict[str, FuzzyVariable] = {v.name: FuzzyVariable(v) for v in config.variables}
        self.rules: List[Tuple[Dict[str, str], float]] = config.rules
        self.threshold: float = config.threshold

    def _compute_risk_score_for_row(self, row: pd.Series) -> float:
        rule_outputs: List[float] = []
        for antecedents, weight in self.rules:
            memberships: List[float] = []
            for var_name, term_name in antecedents.items():
                if var_name not in self.variables:
                    raise ValueError(f"Variable '{var_name}' not defined in fuzzy model")
                value = float(row[var_name])
                mu = self.variables[var_name].membership(term_name, value)
                memberships.append(mu)
            if len(memberships) == 0:
                continue
            firing_strength: float = float(np.minimum.reduce(memberships))
            rule_outputs.append(weight * firing_strength)

        if len(rule_outputs) == 0:
            return 0.0

        max_possible_weight: float = float(sum(abs(w) for _, w in self.rules))
        if max_possible_weight == 0.0:
            return 0.0

        raw_score: float = float(sum(rule_outputs))
        normalized_score: float = max(0.0, min(1.0, raw_score / max_possible_weight))
        return normalized_score

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        return

    def predict_proba(self, X: pd.DataFrame) -> ArrayLike:
        scores: List[float] = [self._compute_risk_score_for_row(row) for _, row in X.iterrows()]
        scores_array: ArrayLike = np.asarray(scores, dtype=float)
        proba: ArrayLike = np.stack([1.0 - scores_array, scores_array], axis=1)
        return proba

    def get_membership_functions(self) -> Dict[str, Dict[str, Tuple[ArrayLike, ArrayLike]]]:
        result: Dict[str, Dict[str, Tuple[ArrayLike, ArrayLike]]] = {}
        for var_name, var in self.variables.items():
            result[var_name] = {}
            for term_name, mu_array in var.terms.items():
                result[var_name][term_name] = (var.universe, mu_array)
        return result


# ==============================================
# NeuroFuzzy model
# ==============================================


class NeuroFuzzyModel(BaseRiskModel):
    def __init__(self, config: NeuroFuzzyConfig, random_state: int) -> None:
        self.config: NeuroFuzzyConfig = config
        self.random_state: int = random_state
        self.variables: Dict[str, FuzzyVariable] = {v.name: FuzzyVariable(v) for v in config.fuzzy_variables}
        self.term_order: List[Tuple[str, str]] = self._build_term_order()
        self.mlp: Optional[MLPClassifier] = None

    def _build_term_order(self) -> List[Tuple[str, str]]:
        term_list: List[Tuple[str, str]] = []
        for var in self.config.fuzzy_variables:
            for term_name in var.terms.keys():
                term_list.append((var.name, term_name))
        return term_list

    def _transform_to_fuzzy_features(self, X: pd.DataFrame) -> ArrayLike:
        n_samples: int = X.shape[0]
        n_terms: int = len(self.term_order)
        fuzzy_features: ArrayLike = np.zeros((n_samples, n_terms), dtype=float)

        for i, (_, row) in enumerate(X.iterrows()):
            for j, (var_name, term_name) in enumerate(self.term_order):
                if var_name not in row.index:
                    raise ValueError(f"Variable '{var_name}' not found in input DataFrame")
                value = float(row[var_name])
                mu = self.variables[var_name].membership(term_name, value)
                fuzzy_features[i, j] = mu

        return fuzzy_features

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """
        Simple fit used in explain-only mode.
        In full mode we use train_mlp_with_learning_curve and assign self.mlp directly.
        """
        fuzzy_X: ArrayLike = self._transform_to_fuzzy_features(X)
        y_array: IntArrayLike = y.to_numpy(dtype=np.int64)

        clf = MLPClassifier(
            hidden_layer_sizes=self.config.mlp_config.hidden_layer_sizes,
            max_iter=self.config.mlp_config.max_iter,
            alpha=self.config.mlp_config.alpha,
            learning_rate_init=self.config.mlp_config.learning_rate_init,
            random_state=self.random_state,
        )
        self.mlp = clf
        clf.fit(fuzzy_X, y_array)

    def predict_proba(self, X: pd.DataFrame) -> ArrayLike:
        if self.mlp is None:
            raise RuntimeError("NeuroFuzzyModel must be fitted before calling predict_proba")

        fuzzy_X: ArrayLike = self._transform_to_fuzzy_features(X)
        proba = self.mlp.predict_proba(fuzzy_X)
        return cast(ArrayLike, proba)

    def get_fuzzy_feature_names(self) -> List[str]:
        return [f"{var_name}_{term_name}" for var_name, term_name in self.term_order]

    def get_membership_functions(self) -> Dict[str, Dict[str, Tuple[ArrayLike, ArrayLike]]]:
        result: Dict[str, Dict[str, Tuple[ArrayLike, ArrayLike]]] = {}
        for var_name, var in self.variables.items():
            result[var_name] = {}
            for term_name, mu_array in var.terms.items():
                result[var_name][term_name] = (var.universe, mu_array)
        return result


# ==============================================
# Metrics and evaluation utilities
# ==============================================


@dataclass
class MetricsResult:
    roc_auc: float
    pr_auc: float
    brier: float
    average_precision: float
    confusion: IntArrayLike


def compute_metrics(y_true: pd.Series, y_proba: ArrayLike, positive_label: int) -> MetricsResult:
    y_true_array: IntArrayLike = y_true.to_numpy(dtype=np.int64)
    y_score: ArrayLike = y_proba[:, 1]

    roc_auc_val: float = float(roc_auc_score(y_true_array, y_score))
    precision, recall, _ = precision_recall_curve(y_true_array, y_score, pos_label=positive_label)
    pr_auc_val: float = float(auc(recall, precision))
    avg_prec: float = float(average_precision_score(y_true_array, y_score))
    brier_val: float = float(brier_score_loss(y_true_array, y_score))
    y_pred_label: IntArrayLike = cast(IntArrayLike, (y_score >= 0.5).astype(int))
    cm: IntArrayLike = cast(IntArrayLike, confusion_matrix(y_true_array, y_pred_label, labels=[0, 1]))

    return MetricsResult(
        roc_auc=roc_auc_val,
        pr_auc=pr_auc_val,
        brier=brier_val,
        average_precision=avg_prec,
        confusion=cm,
    )


# ==============================================
# Plotting helpers
# ==============================================


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def plot_roc_curve(
    y_true: pd.Series,
    y_proba: ArrayLike,
    model_name: str,
    output_dir: str,
) -> None:
    y_true_array: IntArrayLike = y_true.to_numpy(dtype=np.int64)
    y_score: ArrayLike = y_proba[:, 1]
    fpr, tpr, _ = roc_curve(y_true_array, y_score)
    roc_auc_val: float = float(roc_auc_score(y_true_array, y_score))

    plt.figure()
    plt.plot(fpr, tpr, label=f"{model_name} (AUC = {roc_auc_val:.3f})")
    plt.plot([0.0, 1.0], [0.0, 1.0], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {model_name}")
    plt.legend(loc="lower right")
    plt.tight_layout()

    out_path: str = os.path.join(output_dir, f"roc_{model_name}.png")
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_pr_curve(
    y_true: pd.Series,
    y_proba: ArrayLike,
    model_name: str,
    output_dir: str,
) -> None:
    y_true_array: IntArrayLike = y_true.to_numpy(dtype=np.int64)
    y_score: ArrayLike = y_proba[:, 1]
    precision, recall, _ = precision_recall_curve(y_true_array, y_score)
    pr_auc_val: float = float(auc(recall, precision))

    plt.figure()
    plt.plot(recall, precision, label=f"{model_name} (AUC = {pr_auc_val:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision Recall Curve - {model_name}")
    plt.legend(loc="lower left")
    plt.tight_layout()

    out_path: str = os.path.join(output_dir, f"pr_{model_name}.png")
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_calibration(
    y_true: pd.Series,
    y_proba: ArrayLike,
    model_name: str,
    output_dir: str,
    n_bins: int = 10,
) -> None:
    y_true_array: IntArrayLike = y_true.to_numpy(dtype=np.int64)
    y_score: ArrayLike = y_proba[:, 1]

    prob_true, prob_pred = calibration_curve(y_true_array, y_score, n_bins=n_bins)

    plt.figure()
    plt.plot(prob_pred, prob_true, marker="o", linewidth=1, label=model_name)
    plt.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="gray")
    plt.xlabel("Predicted probability")
    plt.ylabel("Observed fraction of positives")
    plt.title(f"Calibration Curve - {model_name}")
    plt.legend(loc="upper left")
    plt.tight_layout()

    out_path: str = os.path.join(output_dir, f"calibration_{model_name}.png")
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_confusion_matrix(
    cm: IntArrayLike,
    model_name: str,
    output_dir: str,
    normalize: bool = True,
) -> None:
    if normalize:
        cm_normalized: ArrayLike = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        display_matrix: ArrayLike = cm_normalized
    else:
        display_matrix = cm.astype(float)

    plt.figure()
    plt.imshow(display_matrix, interpolation="nearest")
    plt.colorbar()
    tick_marks: IntArrayLike = cast(IntArrayLike, np.arange(2))
    plt.xticks(tick_marks, ["Survived", "Died"])
    plt.yticks(tick_marks, ["Survived", "Died"])

    fmt: str = ".2f" if normalize else "d"
    thresh: float = float(display_matrix.max() / 2.0)

    for i in range(2):
        for j in range(2):
            value = display_matrix[i, j]
            plt.text(
                j,
                i,
                format(value, fmt),
                horizontalalignment="center",
                color="white" if value > thresh else "black",
            )

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()

    out_path: str = os.path.join(output_dir, f"confusion_{model_name}.png")
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_fuzzy_memberships(
    membership_info: Dict[str, Dict[str, Tuple[ArrayLike, ArrayLike]]],
    model_name: str,
    output_dir: str,
) -> None:
    for var_name, terms in membership_info.items():
        plt.figure()
        for term_name, (universe, mu_array) in terms.items():
            plt.plot(universe, mu_array, label=term_name)
        plt.xlabel(var_name)
        plt.ylabel("Membership degree")
        plt.title(f"Membership Functions - {model_name} - {var_name}")
        plt.legend()
        plt.tight_layout()

        out_path: str = os.path.join(output_dir, f"membership_{model_name}_{var_name}.png")
        plt.savefig(out_path, dpi=300)
        plt.close()


def plot_training_loss_curve(
    clf: MLPClassifier,
    model_name: str,
    output_dir: str,
) -> None:
    if not hasattr(clf, "loss_curve_"):
        return

    loss_curve = getattr(clf, "loss_curve_", None)
    if loss_curve is None:
        return

    plt.figure()
    plt.plot(range(1, len(loss_curve) + 1), loss_curve)
    plt.xlabel("Iteration")
    plt.ylabel("Training loss")
    plt.title(f"Training Loss Curve - {model_name}")
    plt.tight_layout()
    out_path: str = os.path.join(output_dir, f"training_loss_{model_name}.png")
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_learning_curve_auc(
    epochs: List[int],
    train_auc: List[float],
    val_auc: List[float],
    model_name: str,
    output_dir: str,
) -> None:
    if len(epochs) == 0:
        return

    plt.figure()
    plt.plot(epochs, train_auc, label="Train AUC")
    plt.plot(epochs, val_auc, label="Val AUC")
    plt.xlabel("Epoch")
    plt.ylabel("AUC")
    plt.title(f"Learning Curve (AUC) - {model_name}")
    plt.legend(loc="lower right")
    plt.tight_layout()
    out_path: str = os.path.join(output_dir, f"learning_curve_{model_name}.png")
    plt.savefig(out_path, dpi=300)
    plt.close()


def plot_full_evaluation(
    y_test: pd.Series,
    y_proba: ArrayLike,
    metrics: MetricsResult,
    model_name: str,
    output_dir: str,
) -> None:
    plot_roc_curve(y_test, y_proba, model_name, output_dir)
    plot_pr_curve(y_test, y_proba, model_name, output_dir)
    plot_calibration(y_test, y_proba, model_name, output_dir)
    plot_confusion_matrix(metrics.confusion, model_name, output_dir, normalize=True)


# ==============================================
# Explainability with SHAP
# ==============================================


def run_shap_analysis_neuro(
    model: NeuroMLPModel,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    model_name: str,
    output_dir: str,
) -> None:
    shap = import_with_hint("shap", "shap")

    if model.model is None:
        raise RuntimeError("NeuroMLPModel must be fitted before SHAP analysis")

    clf: MLPClassifier = model.model

    background: ArrayLike = X_train.sample(
        n=min(300, len(X_train)),
        random_state=0,
    ).to_numpy(dtype=float)

    def predict_class1(x: ArrayLike) -> ArrayLike:
        proba = clf.predict_proba(x)
        return proba[:, 1]

    explainer = shap.KernelExplainer(predict_class1, background)
    X_test_np: ArrayLike = X_test.to_numpy(dtype=float)
    shap_values = explainer.shap_values(X_test_np, nsamples=100)

    if isinstance(shap_values, list):
        sv = shap_values[0]
    else:
        sv = shap_values

    try:
        shap.summary_plot(
            sv,
            X_test,
            show=False,
            plot_type="bar",
        )
        plt.title(f"SHAP Feature Importance - {model_name}")
        plt.tight_layout()
        out_path_bar: str = os.path.join(output_dir, f"shap_bar_{model_name}.png")
        plt.savefig(out_path_bar, dpi=300)
        plt.close()

        shap.summary_plot(
            sv,
            X_test,
            show=False,
        )
        plt.title(f"SHAP Summary - {model_name}")
        plt.tight_layout()
        out_path_summary: str = os.path.join(output_dir, f"shap_summary_{model_name}.png")
        plt.savefig(out_path_summary, dpi=300)
        plt.close()
    except Exception as exc:
        print(f"[WARN] SHAP plotting for Neuro model failed: {exc}")


def run_shap_analysis_neurofuzzy(
    model: NeuroFuzzyModel,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    model_name: str,
    output_dir: str,
) -> None:
    shap = import_with_hint("shap", "shap")

    if model.mlp is None:
        raise RuntimeError("NeuroFuzzyModel must be fitted before SHAP analysis")

    mlp_local: MLPClassifier = model.mlp

    def predict_proba_fuzzy(x: ArrayLike) -> ArrayLike:
        proba = mlp_local.predict_proba(x)
        return proba[:, 1]

    fuzzy_train: ArrayLike = model._transform_to_fuzzy_features(X_train)
    fuzzy_test: ArrayLike = model._transform_to_fuzzy_features(X_test)

    background: ArrayLike = fuzzy_train[: min(300, fuzzy_train.shape[0]), :]
    explainer = shap.KernelExplainer(predict_proba_fuzzy, background)
    shap_values = explainer.shap_values(fuzzy_test, nsamples=100)

    if isinstance(shap_values, list):
        sv = shap_values[0]
    else:
        sv = shap_values

    feature_names: List[str] = model.get_fuzzy_feature_names()

    try:
        shap.summary_plot(
            sv,
            fuzzy_test,
            feature_names=feature_names,
            show=False,
            plot_type="bar",
        )
        plt.title(f"SHAP Feature Importance - {model_name}")
        plt.tight_layout()
        out_path_bar: str = os.path.join(output_dir, f"shap_bar_{model_name}.png")
        plt.savefig(out_path_bar, dpi=300)
        plt.close()

        shap.summary_plot(
            sv,
            fuzzy_test,
            feature_names=feature_names,
            show=False,
        )
        plt.title(f"SHAP Summary - {model_name}")
        plt.tight_layout()
        out_path_summary: str = os.path.join(output_dir, f"shap_summary_{model_name}.png")
        plt.savefig(out_path_summary, dpi=300)
        plt.close()
    except Exception as exc:
        print(f"[WARN] SHAP plotting for NeuroFuzzy model failed: {exc}")


# ==============================================
# Config builders
# ==============================================


def build_default_configs(
    base_output_dir: str,
) -> Tuple[PathsConfig, ExperimentConfig, MLPConfig, FuzzyModelConfig, NeuroFuzzyConfig, RunConfig]:
    paths = PathsConfig(
        data_csv="mimic_iv_icustay_first24h.csv",
        output_dir=base_output_dir,
    )

    exp_cfg = ExperimentConfig(
        label_col="mortality",
        feature_cols=None,
        fuzzy_features=[
            "age",
            "lactate",
            "mean_arterial_pressure",
            "creatinine",
            "spo2",
        ],
        test_size=0.2,
        val_size=0.2,
        random_state=42,
        positive_label=1,
    )

    mlp_cfg = MLPConfig(
        hidden_layer_sizes=(64, 32),
        max_iter=200,   # treated as "n_epochs" in our custom loop
        alpha=1e-4,
        learning_rate_init=1e-3,
    )

    fuzzy_vars: List[FuzzyVariableConfig] = [
        FuzzyVariableConfig(
            name="age",
            universe_min=18.0,
            universe_max=90.0,
            terms={
                "young": (18.0, 30.0, 45.0),
                "middle": (35.0, 50.0, 65.0),
                "old": (55.0, 75.0, 90.0),
            },
        ),
        FuzzyVariableConfig(
            name="lactate",
            universe_min=0.5,
            universe_max=8.0,
            terms={
                "normal": (0.5, 1.0, 2.0),
                "moderate": (1.5, 2.5, 4.0),
                "high": (3.0, 5.0, 8.0),
            },
        ),
        FuzzyVariableConfig(
            name="mean_arterial_pressure",
            universe_min=40.0,
            universe_max=120.0,
            terms={
                "low": (40.0, 55.0, 70.0),
                "normal": (60.0, 75.0, 90.0),
                "high": (80.0, 100.0, 120.0),
            },
        ),
        FuzzyVariableConfig(
            name="creatinine",
            universe_min=0.3,
            universe_max=5.0,
            terms={
                "normal": (0.3, 0.9, 1.3),
                "elevated": (1.0, 1.8, 3.0),
                "high": (2.0, 3.5, 5.0),
            },
        ),
        FuzzyVariableConfig(
            name="spo2",
            universe_min=70.0,
            universe_max=100.0,
            terms={
                "very_low": (70.0, 80.0, 88.0),
                "low": (85.0, 90.0, 94.0),
                "normal": (92.0, 96.0, 100.0),
            },
        ),
    ]

    fuzzy_rules: List[Tuple[Dict[str, str], float]] = [
        (
            {
                "lactate": "high",
                "mean_arterial_pressure": "low",
            },
            1.0,
        ),
        (
            {
                "age": "old",
                "creatinine": "high",
            },
            0.8,
        ),
        (
            {
                "spo2": "very_low",
            },
            0.7,
        ),
        (
            {
                "age": "young",
                "lactate": "normal",
                "mean_arterial_pressure": "normal",
            },
            0.1,
        ),
    ]

    fuzzy_cfg = FuzzyModelConfig(
        variables=fuzzy_vars,
        rules=fuzzy_rules,
        threshold=0.5,
    )

    neurofuzzy_cfg = NeuroFuzzyConfig(
        fuzzy_variables=fuzzy_vars,
        mlp_config=mlp_cfg,
    )

    mode = os.environ.get("NF_RUN_MODE", "full").lower()
    if mode not in {"full", "explain"}:
        print(f"[WARN] Unknown NF_RUN_MODE='{mode}', defaulting to 'full'")
        mode = "full"

    run_cfg = RunConfig(
        mode=mode,
        save_models=True,
        run_shap=True,
        run_plots=True,
    )

    return paths, exp_cfg, mlp_cfg, fuzzy_cfg, neurofuzzy_cfg, run_cfg


# ==============================================
# Model persistence helpers
# ==============================================


def save_models_and_scaler(
    output_dir: str,
    neuro_model: NeuroMLPModel,
    neurofuzzy_model: NeuroFuzzyModel,
    scaler: StandardScaler,
) -> None:
    model_dir = os.path.join(output_dir, "saved_models")
    ensure_dir(model_dir)

    joblib.dump(neuro_model, os.path.join(model_dir, "neuro_model.joblib"))
    joblib.dump(neurofuzzy_model, os.path.join(model_dir, "neurofuzzy_model.joblib"))
    joblib.dump(scaler, os.path.join(model_dir, "scaler.joblib"))
    print(f"Saved models and scaler to '{model_dir}'")


def load_models_and_scaler(
    output_dir: str,
) -> Tuple[NeuroMLPModel, NeuroFuzzyModel, StandardScaler]:
    model_dir = os.path.join(output_dir, "saved_models")
    neuro_model: NeuroMLPModel = joblib.load(os.path.join(model_dir, "neuro_model.joblib"))
    neurofuzzy_model: NeuroFuzzyModel = joblib.load(os.path.join(model_dir, "neurofuzzy_model.joblib"))
    scaler: StandardScaler = joblib.load(os.path.join(model_dir, "scaler.joblib"))
    print(f"Loaded models and scaler from '{model_dir}'")
    return neuro_model, neurofuzzy_model, scaler


# ==============================================
# Generic MLP training with learning curve
# ==============================================


def train_mlp_with_learning_curve(
    X_train: Any,
    y_train: pd.Series,
    X_val: Any,
    y_val: pd.Series,
    mlp_cfg: MLPConfig,
    random_state: int,
    positive_label: int,
) -> Tuple[MLPClassifier, List[int], List[float], List[float]]:
    """
    Train an MLP with warm_start and max_iter=1 in a loop to collect epoch-wise
    train/val AUC. X_* can be numpy arrays or DataFrames.
    """
    n_epochs = mlp_cfg.max_iter

    clf = MLPClassifier(
        hidden_layer_sizes=mlp_cfg.hidden_layer_sizes,
        max_iter=1,
        alpha=mlp_cfg.alpha,
        learning_rate_init=mlp_cfg.learning_rate_init,
        warm_start=True,
        random_state=random_state,
    )

    epochs: List[int] = []
    train_auc_list: List[float] = []
    val_auc_list: List[float] = []

    X_train_np: ArrayLike = np.asarray(X_train, dtype=float)
    y_train_np: IntArrayLike = y_train.to_numpy(dtype=np.int64)
    X_val_np: ArrayLike = np.asarray(X_val, dtype=float)

    for epoch in range(1, n_epochs + 1):
        clf.fit(X_train_np, y_train_np)

        train_proba = clf.predict_proba(X_train_np)
        val_proba = clf.predict_proba(X_val_np)

        metrics_train = compute_metrics(y_train, train_proba, positive_label)
        metrics_val = compute_metrics(y_val, val_proba, positive_label)

        epochs.append(epoch)
        train_auc_list.append(metrics_train.roc_auc)
        val_auc_list.append(metrics_val.roc_auc)

    return clf, epochs, train_auc_list, val_auc_list


# ==============================================
# Orchestration
# ==============================================


def main() -> None:
    check_dependencies()

    base_output_dir: str = "mimic_iv_neurofuzzy_outputs"
    ensure_dir(base_output_dir)

    paths, exp_cfg, mlp_cfg, fuzzy_cfg, neurofuzzy_cfg, run_cfg = build_default_configs(base_output_dir)

    X, y = load_mimic_cohort(paths, exp_cfg)

    for f_name in exp_cfg.fuzzy_features:
        if f_name not in X.columns:
            raise ValueError(f"Fuzzy feature '{f_name}' not found in numeric feature set")

    # ============================
    # EXPLAIN-ONLY MODE
    # ============================
    if run_cfg.mode == "explain":
        print("Running in EXPLAIN-ONLY mode (no retraining, only metrics/plots/SHAP).")

        X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split(
            X,
            y,
            test_size=exp_cfg.test_size,
            val_size=exp_cfg.val_size,
            random_state=exp_cfg.random_state,
            positive_label=exp_cfg.positive_label,
        )

        X_train_scaled, X_val_scaled, X_test_scaled, scaler = standardize_features(X_train, X_val, X_test)
        neuro_model, neurofuzzy_model, _ = load_models_and_scaler(base_output_dir)

        neuro_test_proba = neuro_model.predict_proba(X_test_scaled)
        neuro_metrics_test = compute_metrics(y_test, neuro_test_proba, exp_cfg.positive_label)
        print("Neuro model test metrics (explain-only):", neuro_metrics_test)

        if run_cfg.run_plots:
            plot_full_evaluation(y_test, neuro_test_proba, neuro_metrics_test, "Neuro", base_output_dir)
            if neuro_model.model is not None:
                plot_training_loss_curve(neuro_model.model, "Neuro", base_output_dir)

        if run_cfg.run_shap:
            shap_output_dir_neuro: str = os.path.join(base_output_dir, "shap_neuro")
            ensure_dir(shap_output_dir_neuro)
            run_shap_analysis_neuro(neuro_model, X_train_scaled, X_test_scaled, "Neuro", shap_output_dir_neuro)

        X_train_fuzzy: pd.DataFrame = X_train[exp_cfg.fuzzy_features].copy()
        X_test_fuzzy: pd.DataFrame = X_test[exp_cfg.fuzzy_features].copy()

        fuzzy_model = FuzzyRiskModel(fuzzy_cfg)
        fuzzy_test_proba: ArrayLike = fuzzy_model.predict_proba(X_test_fuzzy)
        fuzzy_metrics_test = compute_metrics(y_test, fuzzy_test_proba, exp_cfg.positive_label)
        print("Fuzzy model test metrics (explain-only):", fuzzy_metrics_test)

        if run_cfg.run_plots:
            plot_full_evaluation(y_test, fuzzy_test_proba, fuzzy_metrics_test, "Fuzzy", base_output_dir)
            fuzzy_memberships = fuzzy_model.get_membership_functions()
            plot_fuzzy_memberships(fuzzy_memberships, "Fuzzy", base_output_dir)

        neurofuzzy_test_proba: ArrayLike = neurofuzzy_model.predict_proba(X_test_fuzzy)
        neurofuzzy_metrics_test = compute_metrics(y_test, neurofuzzy_test_proba, exp_cfg.positive_label)
        print("NeuroFuzzy model test metrics (explain-only):", neurofuzzy_metrics_test)

        if run_cfg.run_plots:
            plot_full_evaluation(y_test, neurofuzzy_test_proba, neurofuzzy_metrics_test, "NeuroFuzzy", base_output_dir)
            neurofuzzy_memberships = neurofuzzy_model.get_membership_functions()
            plot_fuzzy_memberships(neurofuzzy_memberships, "NeuroFuzzy", base_output_dir)

        if run_cfg.run_shap:
            shap_output_dir_nf: str = os.path.join(base_output_dir, "shap_neurofuzzy")
            ensure_dir(shap_output_dir_nf)
            run_shap_analysis_neurofuzzy(neurofuzzy_model, X_train_fuzzy, X_test_fuzzy, "NeuroFuzzy", shap_output_dir_nf)

        return

    # ============================
    # FULL MODE
    # ============================
    print("Running in FULL mode (train + metrics + plots + SHAP).")

    X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split(
        X,
        y,
        test_size=exp_cfg.test_size,
        val_size=exp_cfg.val_size,
        random_state=exp_cfg.random_state,
        positive_label=exp_cfg.positive_label,
    )

    X_train_scaled, X_val_scaled, X_test_scaled, scaler = standardize_features(X_train, X_val, X_test)

    metrics_rows: List[Dict[str, Any]] = []

    def append_metrics_rows(
        model_name: str,
        split_name: str,
        result: MetricsResult,
    ) -> None:
        tn, fp, fn, tp = result.confusion.ravel()
        metrics_rows.append(
            {
                "model": model_name,
                "split": split_name,
                "roc_auc": result.roc_auc,
                "pr_auc": result.pr_auc,
                "average_precision": result.average_precision,
                "brier": result.brier,
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            }
        )

    # ==========================================
    # Neuro model with learning curve
    # ==========================================
    print("Training Neuro (MLP) model on standardized numeric features with learning curve...")
    neuro_model = NeuroMLPModel(mlp_config=mlp_cfg, random_state=exp_cfg.random_state)

    clf_neuro, epochs_neuro, train_auc_neuro, val_auc_neuro = train_mlp_with_learning_curve(
        X_train_scaled,
        y_train,
        X_val_scaled,
        y_val,
        mlp_cfg=mlp_cfg,
        random_state=exp_cfg.random_state,
        positive_label=exp_cfg.positive_label,
    )
    neuro_model.model = clf_neuro

    neuro_train_proba: ArrayLike = neuro_model.predict_proba(X_train_scaled)
    neuro_val_proba: ArrayLike = neuro_model.predict_proba(X_val_scaled)
    neuro_test_proba: ArrayLike = neuro_model.predict_proba(X_test_scaled)

    neuro_metrics_train = compute_metrics(y_train, neuro_train_proba, exp_cfg.positive_label)
    neuro_metrics_val = compute_metrics(y_val, neuro_val_proba, exp_cfg.positive_label)
    neuro_metrics_test = compute_metrics(y_test, neuro_test_proba, exp_cfg.positive_label)

    print("Neuro model train metrics:", neuro_metrics_train)
    print("Neuro model val metrics:", neuro_metrics_val)
    print("Neuro model test metrics:", neuro_metrics_test)

    append_metrics_rows("Neuro", "train", neuro_metrics_train)
    append_metrics_rows("Neuro", "val", neuro_metrics_val)
    append_metrics_rows("Neuro", "test", neuro_metrics_test)

    if run_cfg.run_plots:
        plot_full_evaluation(y_test, neuro_test_proba, neuro_metrics_test, "Neuro", base_output_dir)
        plot_training_loss_curve(neuro_model.model, "Neuro", base_output_dir)
        plot_learning_curve_auc(epochs_neuro, train_auc_neuro, val_auc_neuro, "Neuro", base_output_dir)

    # ==========================================
    # Fuzzy model
    # ==========================================
    print("Evaluating Fuzzy model on fuzzy core features...")
    X_train_fuzzy: pd.DataFrame = X_train[exp_cfg.fuzzy_features].copy()
    X_val_fuzzy: pd.DataFrame = X_val[exp_cfg.fuzzy_features].copy()
    X_test_fuzzy: pd.DataFrame = X_test[exp_cfg.fuzzy_features].copy()

    fuzzy_model = FuzzyRiskModel(fuzzy_cfg)
    fuzzy_model.fit(X_train_fuzzy, y_train)

    fuzzy_train_proba: ArrayLike = fuzzy_model.predict_proba(X_train_fuzzy)
    fuzzy_val_proba: ArrayLike = fuzzy_model.predict_proba(X_val_fuzzy)
    fuzzy_test_proba: ArrayLike = fuzzy_model.predict_proba(X_test_fuzzy)

    fuzzy_metrics_train = compute_metrics(y_train, fuzzy_train_proba, exp_cfg.positive_label)
    fuzzy_metrics_val = compute_metrics(y_val, fuzzy_val_proba, exp_cfg.positive_label)
    fuzzy_metrics_test = compute_metrics(y_test, fuzzy_test_proba, exp_cfg.positive_label)

    print("Fuzzy model train metrics:", fuzzy_metrics_train)
    print("Fuzzy model val metrics:", fuzzy_metrics_val)
    print("Fuzzy model test metrics:", fuzzy_metrics_test)

    append_metrics_rows("Fuzzy", "train", fuzzy_metrics_train)
    append_metrics_rows("Fuzzy", "val", fuzzy_metrics_val)
    append_metrics_rows("Fuzzy", "test", fuzzy_metrics_test)

    if run_cfg.run_plots:
        plot_full_evaluation(y_test, fuzzy_test_proba, fuzzy_metrics_test, "Fuzzy", base_output_dir)
        fuzzy_memberships = fuzzy_model.get_membership_functions()
        plot_fuzzy_memberships(fuzzy_memberships, "Fuzzy", base_output_dir)

    # ==========================================
    # NeuroFuzzy model with learning curve
    # ==========================================
    print("Training NeuroFuzzy model with learning curve...")
    neurofuzzy_model = NeuroFuzzyModel(neurofuzzy_cfg, random_state=exp_cfg.random_state)

    fuzzy_train_np = neurofuzzy_model._transform_to_fuzzy_features(X_train_fuzzy)
    fuzzy_val_np = neurofuzzy_model._transform_to_fuzzy_features(X_val_fuzzy)

    clf_nf, epochs_nf, train_auc_nf, val_auc_nf = train_mlp_with_learning_curve(
        fuzzy_train_np,
        y_train,
        fuzzy_val_np,
        y_val,
        mlp_cfg=mlp_cfg,
        random_state=exp_cfg.random_state,
        positive_label=exp_cfg.positive_label,
    )
    neurofuzzy_model.mlp = clf_nf

    neurofuzzy_train_proba: ArrayLike = neurofuzzy_model.predict_proba(X_train_fuzzy)
    neurofuzzy_val_proba: ArrayLike = neurofuzzy_model.predict_proba(X_val_fuzzy)
    neurofuzzy_test_proba: ArrayLike = neurofuzzy_model.predict_proba(X_test_fuzzy)

    neurofuzzy_metrics_train = compute_metrics(y_train, neurofuzzy_train_proba, exp_cfg.positive_label)
    neurofuzzy_metrics_val = compute_metrics(y_val, neurofuzzy_val_proba, exp_cfg.positive_label)
    neurofuzzy_metrics_test = compute_metrics(y_test, neurofuzzy_test_proba, exp_cfg.positive_label)

    print("NeuroFuzzy model train metrics:", neurofuzzy_metrics_train)
    print("NeuroFuzzy model val metrics:", neurofuzzy_metrics_val)
    print("NeuroFuzzy model test metrics:", neurofuzzy_metrics_test)

    append_metrics_rows("NeuroFuzzy", "train", neurofuzzy_metrics_train)
    append_metrics_rows("NeuroFuzzy", "val", neurofuzzy_metrics_val)
    append_metrics_rows("NeuroFuzzy", "test", neurofuzzy_metrics_test)

    if run_cfg.run_plots:
        plot_full_evaluation(y_test, neurofuzzy_test_proba, neurofuzzy_metrics_test, "NeuroFuzzy", base_output_dir)
        plot_training_loss_curve(neurofuzzy_model.mlp, "NeuroFuzzy", base_output_dir)
        plot_learning_curve_auc(epochs_nf, train_auc_nf, val_auc_nf, "NeuroFuzzy", base_output_dir)
        neurofuzzy_memberships = neurofuzzy_model.get_membership_functions()
        plot_fuzzy_memberships(neurofuzzy_memberships, "NeuroFuzzy", base_output_dir)

    # ==========================================
    # SHAP (optional)
    # ==========================================
    if run_cfg.run_shap:
        shap_output_dir_neuro: str = os.path.join(base_output_dir, "shap_neuro")
        ensure_dir(shap_output_dir_neuro)
        run_shap_analysis_neuro(neuro_model, X_train_scaled, X_test_scaled, "Neuro", shap_output_dir_neuro)

        shap_output_dir_nf: str = os.path.join(base_output_dir, "shap_neurofuzzy")
        ensure_dir(shap_output_dir_nf)
        run_shap_analysis_neurofuzzy(neurofuzzy_model, X_train_fuzzy, X_test_fuzzy, "NeuroFuzzy", shap_output_dir_nf)

    # ==========================================
    # Persist models (optional)
    # ==========================================
    if run_cfg.save_models:
        save_models_and_scaler(base_output_dir, neuro_model, neurofuzzy_model, scaler)

    # ==========================================
    # Persist metrics summary
    # ==========================================
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_path = os.path.join(base_output_dir, "metrics_summary.csv")
    metrics_df.to_csv(metrics_path, index=False)
    print(f"Wrote metrics summary to '{metrics_path}'")


if __name__ == "__main__":
    main()
