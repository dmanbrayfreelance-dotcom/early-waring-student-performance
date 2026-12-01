"""
Module: src.models
Description: Research-grade Machine Learning, Deep Learning, and Stacking Ensemble
             prediction models for the SAL-EC educational early-warning framework.

Prediction Tasks:
  - Task A: Continuous Final Score Regression (0 - 100)
  - Task B: Binary Academic Classification (Pass / Fail)
  - Task C: Multi-Level Academic Risk Classification (Normal, Warning 1, Warning 2)

Architectures:
  - Linear / Logistic Regression
  - Random Forest (Bagging)
  - Gradient Boosted Decision Trees (XGBoost, LightGBM, CatBoost with fallbacks)
  - Support Vector Machines (SVM)
  - PyTorch SAL-EC Dual-Branch Tabular Neural Network with Multi-Class Focal Loss
  - Stacking Ensembles with Out-of-Fold cross-validated meta-learners
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
    StackingClassifier,
    StackingRegressor,
)
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.svm import SVC, SVR

from src.config import (
    BINARY_MAPPING,
    MODELS_DIR,
    RANDOM_SEED,
    RISK_MAPPING,
    TARGET_BINARY,
    TARGET_RISK,
    TARGET_SCORE,
)
from src.utils import get_logger, save_artifact

logger = get_logger("SAL_EC_MODELS")


# ==============================================================================
# 1. MODEL LIBRARY DEPENDENCIES (REQUIRED; checked by require_model_backends)
# ==============================================================================

HAS_XGBOOST = False
try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    pass

HAS_LIGHTGBM = False
try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:
    pass

HAS_CATBOOST = False
try:
    import catboost as cb
    HAS_CATBOOST = True
except ImportError:
    pass

HAS_TORCH = False
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
except ImportError:
    pass

HAS_TABNET = False
try:
    from pytorch_tabnet.tab_model import TabNetClassifier, TabNetRegressor
    HAS_TABNET = True
except ImportError:
    pass


# ==============================================================================
# 2. MULTI-CLASS FOCAL LOSS & PYTORCH SAL-EC NETWORK
# ==============================================================================

if HAS_TORCH:
    class FocalLoss(nn.Module):
        """
        Multi-Class Focal Loss for addressing severe academic risk class imbalance.
        FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
        Downweights well-classified normal students and forces the network
        to concentrate on hard minority at-risk students (Warning 2).
        """

        def __init__(
            self,
            gamma: float = 2.0,
            alpha: Optional[Union[List[float], torch.Tensor]] = None,
            reduction: str = "mean",
        ) -> None:
            super().__init__()
            self.gamma = gamma
            self.reduction = reduction
            if alpha is not None:
                if isinstance(alpha, list):
                    alpha = torch.tensor(alpha, dtype=torch.float32)
                self.register_buffer("alpha", alpha)
            else:
                self.alpha = None

        def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            ce_loss = nn.functional.cross_entropy(inputs, targets, reduction="none")
            pt = torch.exp(-ce_loss)
            focal_term = (1.0 - pt) ** self.gamma
            loss = focal_term * ce_loss

            if self.alpha is not None:
                alpha_t = self.alpha[targets]
                loss = alpha_t * loss

            if self.reduction == "mean":
                return loss.mean()
            elif self.reduction == "sum":
                return loss.sum()
            return loss

    class SAL_EC_DualBranchNet(nn.Module):
        """
        PyTorch Dual-Branch Tabular Neural Architecture for SAL-EC Fusion.
        Maintains separate sub-networks for SAL behavioral features and EC
        course/context features, followed by non-linear fusion and output heads.
        """

        def __init__(
            self,
            sal_dim: int,
            ec_dim: int,
            num_classes: int = 3,
            task: str = "multiclass",
            hidden_dim: int = 64,
            dropout: float = 0.25,
        ) -> None:
            super().__init__()
            self.task = task
            self.sal_dim = sal_dim
            self.ec_dim = ec_dim

            # SAL Feature Branch
            self.sal_branch = nn.Sequential(
                nn.Linear(sal_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.BatchNorm1d(hidden_dim // 2),
                nn.ReLU(),
            )

            # EC Feature Branch
            self.ec_branch = nn.Sequential(
                nn.Linear(ec_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.BatchNorm1d(hidden_dim // 2),
                nn.ReLU(),
            )

            # Fusion Layer
            fusion_in = (hidden_dim // 2) + (hidden_dim // 2)
            self.fusion = nn.Sequential(
                nn.Linear(fusion_in, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            )

            # Task Output Head
            if task == "regression":
                self.head = nn.Linear(hidden_dim, 1)
            elif task == "binary":
                self.head = nn.Linear(hidden_dim, 2)
            else:  # multiclass
                self.head = nn.Linear(hidden_dim, num_classes)

        def forward(self, x_sal: torch.Tensor, x_ec: torch.Tensor) -> torch.Tensor:
            sal_rep = self.sal_branch(x_sal)
            ec_rep = self.ec_branch(x_ec)
            fused = torch.cat([sal_rep, ec_rep], dim=1)
            rep = self.fusion(fused)
            out = self.head(rep)
            return out


class PyTorchTabularEstimator(ClassifierMixin, BaseEstimator):
    """
    Scikit-learn compatible classifier wrapping a PyTorch dual-branch tabular network
    with multi-class Focal Loss (inspired by, not a reproduction of, Qin et al.'s SAL&EC).
    Supplementary model: not one of the abstract's seven families and not in the stack.
    Requires PyTorch; there is no silent scikit-learn substitution.
    """

    is_torch_: bool = HAS_TORCH

    def __init__(
        self,
        task: str = "multiclass",
        sal_indices: Optional[List[int]] = None,
        ec_indices: Optional[List[int]] = None,
        epochs: int = 35,
        batch_size: int = 32,
        lr: float = 0.003,
        focal_gamma: float = 2.0,
        random_state: int = RANDOM_SEED,
    ) -> None:
        self.task = task
        self.sal_indices = sal_indices
        self.ec_indices = ec_indices
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.focal_gamma = focal_gamma
        self.random_state = random_state
        # Fitted attributes (model_, classes_) are created in fit() so that sklearn
        # clone()/cross-validation treat a fresh instance as unfitted.

    def fit(self, X: np.ndarray, y: Union[np.ndarray, pd.Series]) -> "PyTorchTabularEstimator":
        y_arr = np.array(y)

        # PyTorch is mandatory: no silent scikit-learn MLP substitution.
        if not self.is_torch_:
            raise ImportError("PyTorch is required for PyTorchTabularEstimator; silent MLP fallback is disabled.")
        torch.manual_seed(self.random_state)
        X = np.asarray(X, dtype=np.float32)

        # Setup feature slices for SAL and EC branches
        n_features = X.shape[1]
        sal_idx = self.sal_indices if self.sal_indices else list(range(n_features // 2))
        ec_idx = self.ec_indices if self.ec_indices else list(range(n_features // 2, n_features))

        x_sal = torch.tensor(X[:, sal_idx], dtype=torch.float32)
        x_ec = torch.tensor(X[:, ec_idx], dtype=torch.float32)

        if self.task == "regression":
            y_tensor = torch.tensor(y_arr, dtype=torch.float32).unsqueeze(1)
            num_classes = 1
            criterion = nn.MSELoss()
        else:
            self.classes_ = np.unique(y_arr)
            num_classes = len(self.classes_)
            # Convert class labels to 0-indexed integers
            label_map = {cls: i for i, cls in enumerate(self.classes_)}
            mapped_y = np.array([label_map[item] for item in y_arr])
            y_tensor = torch.tensor(mapped_y, dtype=torch.long)

            # Compute class weights for Focal Loss
            _, counts = np.unique(mapped_y, return_counts=True)
            weights = (1.0 / (counts + 1e-4))
            weights = weights / weights.sum() * num_classes
            criterion = FocalLoss(gamma=self.focal_gamma, alpha=weights.tolist())

        dataset = TensorDataset(x_sal, x_ec, y_tensor)
        batch = min(self.batch_size, len(X))
        # drop_last avoids a size-1 final batch, which BatchNorm cannot train on
        loader = DataLoader(dataset, batch_size=batch, shuffle=True, drop_last=len(X) > batch)

        self.model_ = SAL_EC_DualBranchNet(
            sal_dim=len(sal_idx),
            ec_dim=len(ec_idx),
            num_classes=num_classes,
            task=self.task,
        )

        optimizer = optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=1e-4)

        self.model_.train()
        for epoch in range(self.epochs):
            for batch_sal, batch_ec, batch_y in loader:
                optimizer.zero_grad()
                out = self.model_(batch_sal, batch_ec)
                loss = criterion(out, batch_y)
                loss.backward()
                optimizer.step()

        self.model_.eval()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_torch_:
            return self.model_.predict(X)

        proba = self.predict_proba(X)
        if self.task == "regression":
            return proba.squeeze()
        return self.classes_[np.argmax(proba, axis=1)]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_torch_:
            if hasattr(self.model_, "predict_proba"):
                return self.model_.predict_proba(X)
            return self.model_.predict(X)

        n_features = X.shape[1]
        sal_idx = self.sal_indices if self.sal_indices else list(range(n_features // 2))
        ec_idx = self.ec_indices if self.ec_indices else list(range(n_features // 2, n_features))

        x_sal = torch.tensor(X[:, sal_idx], dtype=torch.float32)
        x_ec = torch.tensor(X[:, ec_idx], dtype=torch.float32)

        self.model_.eval()
        with torch.no_grad():
            out = self.model_(x_sal, x_ec)
            if self.task == "regression":
                return out.numpy().squeeze()
            probs = nn.functional.softmax(out, dim=1).numpy()
            return probs


# ==============================================================================
# 3. TABNET (GENUINE pytorch-tabnet, SCIKIT-LEARN COMPATIBLE)
# ==============================================================================

def require_model_backends() -> None:
    """
    Fails loudly if any abstract-mandated model library is missing.
    Earlier versions silently substituted scikit-learn models while keeping the
    original names (e.g. an MLP saved as "TabNet"); that behaviour is removed.
    """
    missing = [
        lib for lib, ok in [
            ("xgboost", HAS_XGBOOST),
            ("lightgbm", HAS_LIGHTGBM),
            ("catboost", HAS_CATBOOST),
            ("torch", HAS_TORCH),
            ("pytorch-tabnet", HAS_TABNET),
        ] if not ok
    ]
    if missing:
        raise ImportError(
            f"Required model libraries are not installed: {missing}. "
            "Install the pinned environment with `pip install -r requirements-lock.txt`. "
            "Silent substitution with scikit-learn models is disabled."
        )


class _TabNetSklearnBase(BaseEstimator):
    """
    Thin scikit-learn wrapper around pytorch-tabnet so TabNet can be cloned and used
    inside cross-validation and StackingClassifier / StackingRegressor.

    CPU-bounded defaults for small tabular data (< 1k rows):
      n_d = n_a = 8, n_steps = 3, max_epochs = 50, early-stopping patience = 10.
    Early stopping uses an internal validation split carved from the data passed to
    `fit` only, so no test-set information is used.
    """

    def __init__(
        self,
        n_d: int = 8,
        n_a: int = 8,
        n_steps: int = 3,
        gamma: float = 1.3,
        lambda_sparse: float = 1e-3,
        learning_rate: float = 2e-2,
        max_epochs: int = 50,
        patience: int = 10,
        batch_size: int = 64,
        virtual_batch_size: int = 32,
        valid_fraction: float = 0.15,
        random_state: int = RANDOM_SEED,
    ) -> None:
        self.n_d = n_d
        self.n_a = n_a
        self.n_steps = n_steps
        self.gamma = gamma
        self.lambda_sparse = lambda_sparse
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.patience = patience
        self.batch_size = batch_size
        self.virtual_batch_size = virtual_batch_size
        self.valid_fraction = valid_fraction
        self.random_state = random_state

    def _tabnet_kwargs(self) -> Dict[str, Any]:
        return dict(
            n_d=self.n_d,
            n_a=self.n_a,
            n_steps=self.n_steps,
            gamma=self.gamma,
            lambda_sparse=self.lambda_sparse,
            optimizer_params={"lr": self.learning_rate},
            seed=self.random_state,
            device_name="cpu",
            verbose=0,
        )

    def _fit_kwargs(self, n_train: int) -> Dict[str, Any]:
        batch = int(min(self.batch_size, n_train))
        return dict(
            max_epochs=self.max_epochs,
            patience=self.patience,
            batch_size=batch,
            virtual_batch_size=int(min(self.virtual_batch_size, batch)),
            drop_last=True,  # avoids size-1 BatchNorm batches on tiny folds
        )


class TabNetSklearnClassifier(ClassifierMixin, _TabNetSklearnBase):
    """Genuine pytorch-tabnet TabNetClassifier with a scikit-learn interface."""

    def fit(self, X: np.ndarray, y: Union[np.ndarray, pd.Series]) -> "TabNetSklearnClassifier":
        require_model_backends()
        X = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y)
        self.classes_ = np.unique(y_arr)
        y_enc = np.searchsorted(self.classes_, y_arr)
        self.n_features_in_ = X.shape[1]

        _, counts = np.unique(y_enc, return_counts=True)
        stratify = y_enc if counts.min() >= 2 else None
        X_tr, X_va, y_tr, y_va = train_test_split(
            X, y_enc, test_size=self.valid_fraction, random_state=self.random_state, stratify=stratify
        )
        self.model_ = TabNetClassifier(**self._tabnet_kwargs())
        if len(np.unique(y_va)) < len(self.classes_) or len(np.unique(y_tr)) < len(self.classes_):
            # Tiny/imbalanced folds: the early-stopping split cannot represent every class, so
            # log-loss is undefined. Train the same TabNet for the fixed epoch budget instead.
            self.early_stopping_used_ = False
            self.model_.fit(X, y_enc, **self._fit_kwargs(len(X)))
        else:
            self.early_stopping_used_ = True
            self.model_.fit(
                X_tr, y_tr,
                eval_set=[(X_va, y_va)],
                eval_metric=["logloss"],
                **self._fit_kwargs(len(X_tr)),
            )
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict_proba(np.asarray(X, dtype=np.float32))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class TabNetSklearnRegressor(RegressorMixin, _TabNetSklearnBase):
    """Genuine pytorch-tabnet TabNetRegressor with a scikit-learn interface (standardised target)."""

    def fit(self, X: np.ndarray, y: Union[np.ndarray, pd.Series]) -> "TabNetSklearnRegressor":
        require_model_backends()
        X = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32).ravel()
        self.n_features_in_ = X.shape[1]
        self.y_mean_ = float(y_arr.mean())
        self.y_std_ = float(y_arr.std()) or 1.0
        y_scaled = ((y_arr - self.y_mean_) / self.y_std_).reshape(-1, 1)

        X_tr, X_va, y_tr, y_va = train_test_split(
            X, y_scaled, test_size=self.valid_fraction, random_state=self.random_state
        )
        self.model_ = TabNetRegressor(**self._tabnet_kwargs())
        self.model_.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            eval_metric=["rmse"],
            **self._fit_kwargs(len(X_tr)),
        )
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        pred = self.model_.predict(np.asarray(X, dtype=np.float32)).ravel()
        return pred * self.y_std_ + self.y_mean_


def TabNetEstimator(task: str = "binary", random_state: int = RANDOM_SEED, **kwargs: Any) -> BaseEstimator:
    """Backward-compatible factory: returns the genuine sklearn-compatible TabNet estimator."""
    if task == "regression":
        return TabNetSklearnRegressor(random_state=random_state, **kwargs)
    return TabNetSklearnClassifier(random_state=random_state, **kwargs)


# ==============================================================================
# 4. MODEL FACTORY BUILDERS (ALL SEVEN ABSTRACT FAMILIES, NO SILENT FALLBACKS)
# ==============================================================================
# Bounded CPU settings: 100-200 trees / boosting rounds, single-threaded base learners
# (parallelism comes from the stacking / CV layer), no hyperparameter search.

STACK_CV_FOLDS: int = 5


def _xgb(task: str, random_state: int) -> Any:
    common = dict(n_estimators=100, max_depth=4, learning_rate=0.08, subsample=0.9,
                  colsample_bytree=0.9, random_state=random_state, n_jobs=1, verbosity=0)
    return xgb.XGBRegressor(**common) if task == "regression" else xgb.XGBClassifier(**common)


def _lgb(task: str, random_state: int, class_weight: Optional[str]) -> Any:
    common = dict(n_estimators=100, max_depth=6, num_leaves=15, learning_rate=0.08,
                  min_child_samples=10, random_state=random_state, n_jobs=1, verbose=-1)
    if task == "regression":
        return lgb.LGBMRegressor(**common)
    return lgb.LGBMClassifier(class_weight=class_weight, **common)


def _cb(task: str, random_state: int, class_weight: Optional[str]) -> Any:
    common = dict(iterations=100, depth=6, learning_rate=0.08, random_seed=random_state,
                  verbose=False, thread_count=1, allow_writing_files=False)
    if task == "regression":
        return cb.CatBoostRegressor(**common)
    auto_w = "Balanced" if class_weight == "balanced" else None
    return cb.CatBoostClassifier(auto_class_weights=auto_w, **common)


def get_regression_models(random_state: int = RANDOM_SEED) -> Dict[str, Any]:
    """Task A: Continuous Final Score Prediction. Returns 7 individual families + stacking."""
    require_model_backends()
    models: Dict[str, Any] = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200, max_depth=10, random_state=random_state, n_jobs=1
        ),
        "Support Vector Regressor": SVR(kernel="rbf", C=1.0),
        "XGBoost Regressor": _xgb("regression", random_state),
        "LightGBM Regressor": _lgb("regression", random_state, None),
        "CatBoost Regressor": _cb("regression", random_state, None),
        "TabNet Regressor": TabNetSklearnRegressor(random_state=random_state),
    }
    stack_base = [
        ("lr", models["Linear Regression"]),
        ("rf", models["Random Forest Regressor"]),
        ("svr", models["Support Vector Regressor"]),
        ("xgb", models["XGBoost Regressor"]),
        ("lgb", models["LightGBM Regressor"]),
        ("cb", models["CatBoost Regressor"]),
        ("tabnet", models["TabNet Regressor"]),
    ]
    models["Stacking Regressor"] = StackingRegressor(
        estimators=stack_base,
        final_estimator=Ridge(alpha=1.0),
        cv=STACK_CV_FOLDS,
        n_jobs=-1,
    )
    return models


def _classifier_registry(
    random_state: int,
    class_weight: Optional[str],
    nn_task: str,
    sal_indices: Optional[List[int]] = None,
    ec_indices: Optional[List[int]] = None,
) -> Dict[str, Any]:
    require_model_backends()
    models: Dict[str, Any] = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight=class_weight, random_state=random_state
        ),
        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=200, max_depth=10, class_weight=class_weight, random_state=random_state, n_jobs=1
        ),
        "Support Vector Machine": SVC(
            kernel="rbf", probability=True, class_weight=class_weight, random_state=random_state
        ),
        "XGBoost Classifier": _xgb("classification", random_state),
        "LightGBM Classifier": _lgb("classification", random_state, class_weight),
        "CatBoost Classifier": _cb("classification", random_state, class_weight),
        "TabNet Classifier": TabNetSklearnClassifier(random_state=random_state),
        # Supplementary model (not one of the abstract's families; not part of the stack)
        "PyTorch Neural Network": PyTorchTabularEstimator(
            task=nn_task, sal_indices=sal_indices, ec_indices=ec_indices,
            epochs=35 if nn_task == "multiclass" else 30, focal_gamma=2.0, random_state=random_state,
        ),
    }
    stack_base = [
        ("lr", models["Logistic Regression"]),
        ("rf", models["Random Forest Classifier"]),
        ("svm", models["Support Vector Machine"]),
        ("xgb", models["XGBoost Classifier"]),
        ("lgb", models["LightGBM Classifier"]),
        ("cb", models["CatBoost Classifier"]),
        ("tabnet", models["TabNet Classifier"]),
    ]
    models["Stacking Classifier"] = StackingClassifier(
        estimators=stack_base,
        final_estimator=LogisticRegression(max_iter=2000, random_state=random_state),
        cv=STACK_CV_FOLDS,
        stack_method="predict_proba",
        n_jobs=-1,
    )
    return models


def get_binary_classification_models(
    random_state: int = RANDOM_SEED,
    class_weight: str = "balanced",
) -> Dict[str, Any]:
    """Task B: Binary Pass/Fail Classification. 7 families + supplementary NN + stacking."""
    return _classifier_registry(random_state, class_weight, nn_task="binary")


def get_multiclass_risk_models(
    random_state: int = RANDOM_SEED,
    class_weight: str = "balanced",
    sal_indices: Optional[List[int]] = None,
    ec_indices: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Task C: Three-Level Risk Classification. 7 families + supplementary NN + stacking."""
    return _classifier_registry(random_state, class_weight, nn_task="multiclass",
                                sal_indices=sal_indices, ec_indices=ec_indices)

# ==============================================================================
# 5. TRAINING & PERSISTENCE ORCHESTRATOR
# ==============================================================================

def train_and_save_model(
    model: Any,
    model_name: str,
    task: str,
    X_train: np.ndarray,
    y_train: Union[np.ndarray, pd.Series],
    save: bool = True,
    mode: Optional[str] = None,
    save_dir: Optional[Path] = None,
) -> Any:
    """
    Fits an individual model and persists the artifact.
    Supports optional mode prefix (e.g. early_warning, full_feature).
    """
    logger.info("Training %s for task '%s' [mode=%s] on %d samples...", model_name, task, mode or "standard", len(X_train))
    model.fit(X_train, y_train)

    if save:
        clean_name = model_name.lower().replace(" ", "_")
        prefix = f"{mode}_" if mode else ""
        filename = f"{prefix}{task}_{clean_name}.joblib"
        path = Path(save_dir or MODELS_DIR) / filename
        save_artifact(model, path)

    return model
