"""Model factories, standardized training/evaluation routines, and feature importance extraction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LassoCV, LogisticRegression, Ridge, RidgeCV
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline

from src.data_loader import (
    BASELINE_FEATURE_COLUMNS,
    BASELINE_NUMERIC_COLUMNS,
    BASELINE_ORDINAL_COLUMNS,
    CS_GROUP_CODE,
    DEFAULT_DATA_PATH,
    DEFAULT_ZIP_PATH,
    RANDOM_STATE,
    DatasetSplits,
    load_cs_enade_dataset,
    load_enade_edition_course,
    split_enade_dataset,
)
from src.dictionaries import (
    CATEGORY_LABELS,
    format_category_label,
    format_encoded_feature_name,
    get_column_description,
    get_short_feature_label,
    normalize_category_code,
)
from src.preprocessing import (
    build_preprocessor,
    get_consolidated_feature_schema,
    prepare_native_categorical_frames,
)

DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
STAGE3_ARTIFACT_PATH = DEFAULT_ARTIFACTS_DIR / "stage3_results.joblib"
STAGE5_ARTIFACT_PATH = DEFAULT_ARTIFACTS_DIR / "stage5_results.joblib"


@dataclass(frozen=True)
class ModelEvaluation:
    """Stores a fitted pipeline, its predictions, and standardized regression metrics."""

    name: str
    pipeline: Pipeline
    y_pred: np.ndarray
    metrics: dict[str, float]


def compute_regression_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute standardized MAE, RMSE, and R² metrics."""
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
        "R²": round(float(r2_score(y_true, y_pred)), 4),
    }


def get_baseline_models(random_state: int = RANDOM_STATE) -> dict[str, RegressorMixin]:
    """Return the Stage 1 baseline regression models."""
    return {
        "Dummy (Média)": DummyRegressor(strategy="mean"),
        "Regressão Linear (Ridge)": Ridge(alpha=1.0),
        "Random Forest (Inicial)": RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            min_samples_leaf=15,
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def train_and_evaluate_models(
    models: Mapping[str, RegressorMixin],
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_eval: pd.DataFrame,
    y_eval: pd.Series,
) -> tuple[pd.DataFrame, dict[str, ModelEvaluation]]:
    """Fit each model inside a cloned preprocessing pipeline on train and evaluate on eval."""
    rows: list[dict[str, object]] = []
    evaluations: dict[str, ModelEvaluation] = {}

    for model_name, estimator in models.items():
        pipeline = Pipeline(
            [
                ("prep", clone(preprocessor)),
                ("model", clone(estimator)),
            ]
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_eval)
        metrics = compute_regression_metrics(y_eval, y_pred)

        rows.append({"Modelo": model_name, **metrics})
        evaluations[model_name] = ModelEvaluation(
            name=model_name,
            pipeline=pipeline,
            y_pred=y_pred,
            metrics=metrics,
        )

    results_df = pd.DataFrame(rows)
    return results_df, evaluations


def extract_tree_feature_importance(
    pipeline: Pipeline,
    top_n: int = 10,
    readable_labels: bool = True,
) -> pd.DataFrame:
    """Extract top-N feature importances from a fitted tree-based pipeline."""
    raw_names = pipeline.named_steps["prep"].get_feature_names_out()
    importances = pipeline.named_steps["model"].feature_importances_

    importance_df = pd.DataFrame(
        {
            "Variavel_Codigo": [name.split("__", maxsplit=1)[-1] for name in raw_names],
            "Variavel": [
                format_encoded_feature_name(name) if readable_labels else name.split("__", maxsplit=1)[-1]
                for name in raw_names
            ],
            "Importancia": importances,
        }
    )
    return (
        importance_df.sort_values(by="Importancia", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )


def get_ab_comparison_models(random_state: int = RANDOM_STATE) -> dict[str, RegressorMixin]:
    """Return the fixed Ridge and Random Forest models used for controlled A/B feature tests."""
    return {
        "Regressão Linear (Ridge)": Ridge(alpha=1.0),
        "Random Forest (Inicial)": RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            min_samples_leaf=15,
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def run_feature_ablation_study(
    df: pd.DataFrame,
    feature_sets: Mapping[str, Mapping[str, Sequence[str]]],
    models: Mapping[str, RegressorMixin] | None = None,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, dict[str, dict[str, ModelEvaluation]]]:
    """Run controlled A/B validation experiments across progressive feature sets."""
    active_models = models if models is not None else get_ab_comparison_models(random_state)
    rows: list[dict[str, object]] = []
    all_evaluations: dict[str, dict[str, ModelEvaluation]] = {}
    baseline_r2: dict[str, float] = {}

    for set_name, schema in feature_sets.items():
        splits = split_enade_dataset(
            df,
            feature_columns=schema["features"],
            numeric_columns=schema["numeric"],
            random_state=random_state,
        )
        preprocessor = build_preprocessor(
            splits.X_train.columns,
            numeric_columns=schema["numeric"],
            ordinal_columns=schema["ordinal"],
        )
        _, evaluations = train_and_evaluate_models(
            models=active_models,
            preprocessor=preprocessor,
            X_train=splits.X_train,
            y_train=splits.y_train,
            X_eval=splits.X_val,
            y_eval=splits.y_val,
        )
        all_evaluations[set_name] = evaluations

        first_eval = next(iter(evaluations.values()))
        n_encoded = len(first_eval.pipeline.named_steps["prep"].get_feature_names_out())

        for model_name, evaluation in evaluations.items():
            if model_name not in baseline_r2:
                baseline_r2[model_name] = evaluation.metrics["R²"]
            delta_r2 = round(evaluation.metrics["R²"] - baseline_r2[model_name], 4)
            rows.append(
                {
                    "Conjunto de Features": set_name,
                    "Modelo": model_name,
                    "Cols. Brutas": len(splits.X_train.columns),
                    "Features Codificadas": n_encoded,
                    "MAE": evaluation.metrics["MAE"],
                    "RMSE": evaluation.metrics["RMSE"],
                    "R²": evaluation.metrics["R²"],
                    "Δ R² vs. Base": delta_r2,
                }
            )

    return pd.DataFrame(rows), all_evaluations


def aggregate_feature_importance_by_column(
    pipeline: Pipeline,
    raw_columns: Sequence[str],
    top_n: int = 15,
) -> pd.DataFrame:
    """Aggregate OneHot-expanded tree feature importances back to raw/engineered column names."""
    encoded_names = pipeline.named_steps["prep"].get_feature_names_out()
    importances = pipeline.named_steps["model"].feature_importances_
    clean_names = [name.split("__", maxsplit=1)[-1] for name in encoded_names]

    rows = []
    for col in raw_columns:
        matched_idx = [
            idx
            for idx, cname in enumerate(clean_names)
            if cname == col or cname.startswith(f"{col}_")
        ]
        total_imp = float(importances[matched_idx].sum()) if matched_idx else 0.0
        rows.append(
            {
                "Variavel_Codigo": col,
                "Variavel": get_short_feature_label(col),
                "Importancia": total_imp,
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values(by="Importancia", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )


def run_lasso_feature_selection(
    splits: DatasetSplits,
    preprocessor: ColumnTransformer,
    models: Mapping[str, RegressorMixin] | None = None,
    random_state: int = RANDOM_STATE,
) -> dict[str, object]:
    """Fit leakage-free LassoCV L1 selection strictly on X_train and evaluate on X_val."""
    active_models = models if models is not None else get_ab_comparison_models(random_state)
    fitted_prep = clone(preprocessor).fit(splits.X_train, splits.y_train)
    X_train_enc = fitted_prep.transform(splits.X_train)
    encoded_names = fitted_prep.get_feature_names_out()
    clean_names = [name.split("__", maxsplit=1)[-1] for name in encoded_names]

    lasso_cv = LassoCV(cv=5, random_state=random_state, max_iter=5000)
    lasso_cv.fit(X_train_enc, splits.y_train)

    selected_mask = np.abs(lasso_cv.coef_) > 1e-4
    selected_encoded_count = int(selected_mask.sum())
    total_encoded_count = int(len(encoded_names))

    selected_raw_columns = []
    dropped_raw_columns = []
    for col in splits.X_train.columns:
        matched_idx = [
            idx
            for idx, cname in enumerate(clean_names)
            if cname == col or cname.startswith(f"{col}_")
        ]
        if any(selected_mask[idx] for idx in matched_idx):
            selected_raw_columns.append(col)
        else:
            dropped_raw_columns.append(col)

    selector = SelectFromModel(lasso_cv, prefit=True, threshold=1e-4)

    comparison_rows: list[dict[str, object]] = []
    selected_evaluations: dict[str, ModelEvaluation] = {}

    for model_name, estimator in active_models.items():
        full_pipe = Pipeline([("prep", clone(preprocessor)), ("model", clone(estimator))])
        full_pipe.fit(splits.X_train, splits.y_train)
        full_pred = full_pipe.predict(splits.X_val)
        full_metrics = compute_regression_metrics(splits.y_val, full_pred)
        comparison_rows.append(
            {
                "Cenário": "Completo (Sem Seleção)",
                "Modelo": model_name,
                "Features Ativas": total_encoded_count,
                **full_metrics,
            }
        )

        sel_pipe = Pipeline(
            [
                ("prep", fitted_prep),
                ("select", selector),
                ("model", clone(estimator)),
            ]
        )
        sel_pipe.named_steps["model"].fit(selector.transform(X_train_enc), splits.y_train)
        sel_pred = sel_pipe.predict(splits.X_val)
        sel_metrics = compute_regression_metrics(splits.y_val, sel_pred)
        comparison_rows.append(
            {
                "Cenário": "Selecionado (LassoCV L1)",
                "Modelo": model_name,
                "Features Ativas": selected_encoded_count,
                **sel_metrics,
            }
        )
        selected_evaluations[model_name] = ModelEvaluation(
            name=f"{model_name} (LassoCV)",
            pipeline=sel_pipe,
            y_pred=sel_pred,
            metrics=sel_metrics,
        )

    return {
        "lasso_alpha": round(float(lasso_cv.alpha_), 4),
        "total_encoded": total_encoded_count,
        "selected_encoded": selected_encoded_count,
        "removed_encoded": total_encoded_count - selected_encoded_count,
        "selected_raw_columns": selected_raw_columns,
        "dropped_raw_columns": dropped_raw_columns,
        "comparison_df": pd.DataFrame(comparison_rows),
        "evaluations": selected_evaluations,
    }


class PyTorchMLPRegressor(BaseEstimator, RegressorMixin):
    """Scikit-learn compatible PyTorch tabular MLP with target scaling and internal early stopping."""

    def __init__(
        self,
        hidden_dims: tuple[int, ...] = (128, 64),
        dropout: float = 0.35,
        lr: float = 2e-3,
        weight_decay: float = 5e-2,
        batch_size: int = 256,
        max_epochs: int = 80,
        patience: int = 10,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.random_state = random_state

    @staticmethod
    def _to_float32(X: Any) -> np.ndarray:
        arr = X.toarray() if sparse.issparse(X) else np.asarray(X)
        return arr.astype(np.float32)

    def _build_network(self, in_features: int) -> Any:
        import torch.nn as nn

        layers: list[Any] = []
        prev_dim = in_features
        for hidden_dim in self.hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.SiLU())
            if self.dropout > 0:
                layers.append(nn.Dropout(self.dropout))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, 1))
        return nn.Sequential(*layers)

    def fit(self, X: Any, y: pd.Series | np.ndarray) -> "PyTorchMLPRegressor":
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        torch.set_num_threads(2)
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        X_arr = self._to_float32(X)
        y_arr = np.asarray(y, dtype=np.float32)
        self.y_mean_ = float(y_arr.mean())
        self.y_std_ = float(y_arr.std()) or 1.0
        y_scaled = ((y_arr - self.y_mean_) / self.y_std_).reshape(-1, 1)

        X_tr, X_es, y_tr, y_es = train_test_split(
            X_arr, y_scaled, test_size=0.12, random_state=self.random_state
        )

        self.in_features_ = X_arr.shape[1]
        self.model_ = self._build_network(self.in_features_)
        optimizer = torch.optim.AdamW(
            self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=4
        )
        criterion = nn.MSELoss()

        loader = DataLoader(
            TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
            batch_size=self.batch_size,
            shuffle=True,
        )
        X_es_t = torch.from_numpy(X_es)
        y_es_t = torch.from_numpy(y_es)

        best_loss = float("inf")
        best_state = None
        epochs_without_improvement = 0

        for _ in range(self.max_epochs):
            self.model_.train()
            for xb, yb in loader:
                if len(xb) < 2:
                    continue
                optimizer.zero_grad()
                loss = criterion(self.model_(xb), yb)
                loss.backward()
                optimizer.step()

            self.model_.eval()
            with torch.no_grad():
                val_loss = float(criterion(self.model_(X_es_t), y_es_t).item())
            scheduler.step(val_loss)

            if val_loss < best_loss - 1e-4:
                best_loss = val_loss
                best_state = {k: v.detach().clone() for k, v in self.model_.state_dict().items()}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= self.patience:
                    break

        if best_state is not None:
            self.model_.load_state_dict(best_state)
        return self

    def predict(self, X: Any) -> np.ndarray:
        import torch

        self.model_.eval()
        X_t = torch.from_numpy(self._to_float32(X))
        with torch.no_grad():
            scaled_pred = self.model_(X_t).numpy().ravel()
        return scaled_pred * self.y_std_ + self.y_mean_


def get_stage3_candidate_models(random_state: int = RANDOM_STATE) -> dict[str, RegressorMixin]:
    """Return initial candidate models spanning Linear, Bagging, Boosting, and Deep Learning."""
    from catboost import CatBoostRegressor
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor

    return {
        "Ridge (Linear)": Ridge(alpha=1.0),
        "Random Forest (Bagging)": RandomForestRegressor(
            n_estimators=150,
            max_depth=15,
            min_samples_leaf=15,
            random_state=random_state,
            n_jobs=1,
        ),
        "LightGBM (Boosting)": LGBMRegressor(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=25,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=random_state,
            n_jobs=1,
            verbose=-1,
        ),
        "XGBoost (Boosting)": XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            min_child_weight=10,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            random_state=random_state,
            n_jobs=1,
            verbosity=0,
        ),
        "CatBoost (Boosting)": CatBoostRegressor(
            iterations=400,
            learning_rate=0.05,
            depth=6,
            l2_leaf_reg=5.0,
            random_seed=random_state,
            verbose=0,
            thread_count=1,
        ),
        "MLP (PyTorch)": PyTorchMLPRegressor(
            hidden_dims=(128, 64),
            dropout=0.35,
            lr=2e-3,
            weight_decay=5e-2,
            batch_size=256,
            max_epochs=80,
            patience=10,
            random_state=random_state,
        ),
    }


def evaluate_models_with_cv(
    models: Mapping[str, RegressorMixin],
    preprocessor: ColumnTransformer,
    splits: DatasetSplits,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, dict[str, ModelEvaluation]]:
    """Run K-Fold CV strictly on X_train, fit on X_train, and compare Train vs. Validation."""
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    rows: list[dict[str, object]] = []
    evaluations: dict[str, ModelEvaluation] = {}

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        for model_name, estimator in models.items():
            pipeline = Pipeline([("prep", clone(preprocessor)), ("model", clone(estimator))])
            cv_jobs = 1 if isinstance(estimator, PyTorchMLPRegressor) else -1
            cv_scores = cross_validate(
                pipeline,
                splits.X_train,
                splits.y_train,
                cv=cv,
                scoring=("r2", "neg_mean_absolute_error"),
                n_jobs=cv_jobs,
            )

            pipeline.fit(splits.X_train, splits.y_train)
            train_pred = pipeline.predict(splits.X_train)
            val_pred = pipeline.predict(splits.X_val)

            train_metrics = compute_regression_metrics(splits.y_train, train_pred)
            val_metrics = compute_regression_metrics(splits.y_val, val_pred)

            rows.append(
                {
                    "Modelo": model_name,
                    "CV R² Média": round(float(cv_scores["test_r2"].mean()), 4),
                    "CV R² DP": round(float(cv_scores["test_r2"].std()), 4),
                    "CV MAE Média": round(float(-cv_scores["test_neg_mean_absolute_error"].mean()), 2),
                    "Train R²": train_metrics["R²"],
                    "Val R²": val_metrics["R²"],
                    "Val MAE": val_metrics["MAE"],
                    "Val RMSE": val_metrics["RMSE"],
                    "Gap (Treino − Val)": round(train_metrics["R²"] - val_metrics["R²"], 4),
                }
            )
            evaluations[model_name] = ModelEvaluation(
                name=model_name,
                pipeline=pipeline,
                y_pred=val_pred,
                metrics=val_metrics,
            )

    summary_df = pd.DataFrame(rows).sort_values(by="Val R²", ascending=False).reset_index(drop=True)
    return summary_df, evaluations


def tune_stage3_models(
    preprocessor: ColumnTransformer,
    splits: DatasetSplits,
    initial_cv_df: pd.DataFrame,
    initial_evaluations: Mapping[str, ModelEvaluation],
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> dict[str, object]:
    """Tune top candidate families with 5-Fold RandomizedSearchCV on X_train and pick the champion."""
    from catboost import CatBoostRegressor
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor

    cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    search_specs: list[tuple[str, str, RegressorMixin, dict[str, list[Any]], int]] = [
        (
            "Ridge",
            "Ridge (Linear)",
            Ridge(),
            {"model__alpha": [1.0, 5.0, 15.0, 30.0, 60.0, 100.0, 200.0]},
            7,
        ),
        (
            "LightGBM",
            "LightGBM (Boosting)",
            LGBMRegressor(random_state=random_state, n_jobs=1, verbose=-1),
            {
                "model__n_estimators": [300, 500, 700],
                "model__learning_rate": [0.02, 0.03, 0.05],
                "model__num_leaves": [15, 23, 31],
                "model__min_child_samples": [25, 40, 60],
                "model__subsample": [0.75, 0.85],
                "model__subsample_freq": [1],
                "model__colsample_bytree": [0.6, 0.75, 0.9],
                "model__reg_alpha": [0.0, 0.5, 2.0],
                "model__reg_lambda": [1.0, 5.0, 15.0],
            },
            12,
        ),
        (
            "XGBoost",
            "XGBoost (Boosting)",
            XGBRegressor(random_state=random_state, n_jobs=1, verbosity=0),
            {
                "model__n_estimators": [300, 500, 700],
                "model__learning_rate": [0.02, 0.03, 0.05],
                "model__max_depth": [3, 4, 5],
                "model__min_child_weight": [10, 20, 35],
                "model__subsample": [0.75, 0.85],
                "model__colsample_bytree": [0.55, 0.70, 0.85],
                "model__reg_alpha": [0.0, 0.5, 2.0],
                "model__reg_lambda": [2.0, 8.0, 20.0],
            },
            12,
        ),
        (
            "CatBoost",
            "CatBoost (Boosting)",
            CatBoostRegressor(random_seed=random_state, verbose=0, thread_count=1),
            {
                "model__iterations": [500, 800, 1100],
                "model__learning_rate": [0.025, 0.04, 0.06],
                "model__depth": [4, 5, 6],
                "model__l2_leaf_reg": [3.0, 6.0, 12.0, 20.0],
                "model__subsample": [0.75, 0.85, 1.0],
            },
            10,
        ),
    ]

    initial_lookup = initial_cv_df.set_index("Modelo").to_dict(orient="index")
    tuning_rows: list[dict[str, object]] = []
    final_rows: list[dict[str, object]] = []
    final_evaluations: dict[str, ModelEvaluation] = {}

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        for family_name, initial_key, estimator, param_dist, n_iter in search_specs:
            pipe = Pipeline([("prep", clone(preprocessor)), ("model", estimator)])
            search = RandomizedSearchCV(
                pipe,
                param_distributions=param_dist,
                n_iter=n_iter,
                cv=cv,
                scoring="r2",
                random_state=random_state,
                n_jobs=-1,
                refit=True,
            )
            search.fit(splits.X_train, splits.y_train)
            best_pipe = search.best_estimator_

            train_pred = best_pipe.predict(splits.X_train)
            val_pred = best_pipe.predict(splits.X_val)
            train_metrics = compute_regression_metrics(splits.y_train, train_pred)
            val_metrics = compute_regression_metrics(splits.y_val, val_pred)

            init_row = initial_lookup[initial_key]
            tuned_label = f"{family_name} (Otimizado)"
            clean_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}

            tuning_rows.append(
                {
                    "Família": family_name,
                    "CV R² Inicial": init_row["CV R² Média"],
                    "CV R² Otimizado": round(float(search.best_score_), 4),
                    "Val R² Inicial": init_row["Val R²"],
                    "Val R² Otimizado": val_metrics["R²"],
                    "Δ Val R²": round(val_metrics["R²"] - float(init_row["Val R²"]), 4),
                    "Val MAE Otimizado": val_metrics["MAE"],
                    "Val RMSE Otimizado": val_metrics["RMSE"],
                    "Train R² Otimizado": train_metrics["R²"],
                    "Melhores Parâmetros": str(clean_params),
                }
            )
            final_rows.append(
                {
                    "Modelo": tuned_label,
                    "CV R² Média": round(float(search.best_score_), 4),
                    "Train R²": train_metrics["R²"],
                    "Val R²": val_metrics["R²"],
                    "Val MAE": val_metrics["MAE"],
                    "Val RMSE": val_metrics["RMSE"],
                    "Gap (Treino − Val)": round(train_metrics["R²"] - val_metrics["R²"], 4),
                }
            )
            final_evaluations[tuned_label] = ModelEvaluation(
                name=tuned_label,
                pipeline=best_pipe,
                y_pred=val_pred,
                metrics=val_metrics,
            )

    for kept_key in ("Random Forest (Bagging)", "MLP (PyTorch)"):
        if kept_key in initial_evaluations and kept_key in initial_lookup:
            row = initial_lookup[kept_key]
            final_rows.append(
                {
                    "Modelo": kept_key,
                    "CV R² Média": row["CV R² Média"],
                    "Train R²": row["Train R²"],
                    "Val R²": row["Val R²"],
                    "Val MAE": row["Val MAE"],
                    "Val RMSE": row["Val RMSE"],
                    "Gap (Treino − Val)": row["Gap (Treino − Val)"],
                }
            )
            final_evaluations[kept_key] = initial_evaluations[kept_key]

    final_comparison_df = (
        pd.DataFrame(final_rows).sort_values(by="Val R²", ascending=False).reset_index(drop=True)
    )
    champion_name = str(final_comparison_df.iloc[0]["Modelo"])

    return {
        "tuning_summary_df": pd.DataFrame(tuning_rows),
        "final_comparison_df": final_comparison_df,
        "final_evaluations": final_evaluations,
        "champion_name": champion_name,
        "champion_evaluation": final_evaluations[champion_name],
    }


class NativeCategoricalModel(RegressorMixin, BaseEstimator):
    """Wraps a native-categorical tree regressor with leakage-free train-derived category alignment."""

    def __init__(
        self,
        model_type: str,
        numeric_columns: Sequence[str],
        params: Mapping[str, Any] | None = None,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.model_type = model_type
        self.numeric_columns = numeric_columns
        self.params = params
        self.random_state = random_state

    def _transform_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = X.copy()
        for col in self.cat_cols_:
            cleaned = X_out[col].fillna("MISSING").astype(str)
            if self.model_type == "catboost":
                X_out[col] = cleaned
            else:
                X_out[col] = pd.Categorical(cleaned, categories=self.categories_[col])
        return X_out

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "NativeCategoricalModel":
        from catboost import CatBoostRegressor
        from lightgbm import LGBMRegressor

        numeric_set = {c.upper() for c in self.numeric_columns}
        self.cat_cols_ = [c for c in X.columns if c.upper() not in numeric_set]
        self.categories_ = {
            col: sorted(X[col].fillna("MISSING").astype(str).unique().tolist())
            for col in self.cat_cols_
        }
        X_prepared = self._transform_frame(X)
        est_params = dict(self.params) if self.params is not None else {}

        if self.model_type == "lightgbm":
            self.estimator_ = LGBMRegressor(
                random_state=self.random_state, n_jobs=-1, verbose=-1, **est_params
            )
            self.estimator_.fit(X_prepared, y)
        elif self.model_type == "histgb":
            self.estimator_ = HistGradientBoostingRegressor(
                categorical_features="from_dtype", random_state=self.random_state, **est_params
            )
            self.estimator_.fit(X_prepared, y)
        elif self.model_type == "catboost":
            self.estimator_ = CatBoostRegressor(
                random_seed=self.random_state, verbose=0, thread_count=-1, **est_params
            )
            self.estimator_.fit(X_prepared, y, cat_features=self.cat_cols_)
        else:
            raise ValueError(f"Unsupported native model_type: {self.model_type}")
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.estimator_.predict(self._transform_frame(X))


class StackingEnsembleModel:
    """Out-of-fold Stacking ensemble combining heterogeneous fitted base models via RidgeCV."""

    def __init__(
        self,
        base_models: Mapping[str, Any],
        meta_learner: RidgeCV,
    ) -> None:
        self.base_models = dict(base_models)
        self.meta_learner = meta_learner
        self.model_names = list(self.base_models.keys())

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        base_preds = np.column_stack([self.base_models[name].predict(X) for name in self.model_names])
        return self.meta_learner.predict(base_preds)

    @property
    def weights(self) -> dict[str, float]:
        return {
            name: round(float(coef), 4)
            for name, coef in zip(self.model_names, self.meta_learner.coef_)
        }


def run_advanced_techniques_and_stacking(
    splits: DatasetSplits,
    numeric_columns: Sequence[str],
    tuned_evaluations: Mapping[str, ModelEvaluation],
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> dict[str, object]:
    """Evaluate native-categorical boosters and build an out-of-fold Stacking ensemble on X_train."""
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    native_specs: dict[str, NativeCategoricalModel] = {
        "LightGBM (Cat. Nativas)": NativeCategoricalModel(
            model_type="lightgbm",
            numeric_columns=numeric_columns,
            params={
                "n_estimators": 500,
                "learning_rate": 0.02,
                "num_leaves": 31,
                "min_child_samples": 40,
                "subsample": 0.85,
                "subsample_freq": 1,
                "colsample_bytree": 0.85,
                "reg_lambda": 5.0,
            },
            random_state=random_state,
        ),
        "HistGB (Cat. Nativas)": NativeCategoricalModel(
            model_type="histgb",
            numeric_columns=numeric_columns,
            params={
                "max_iter": 400,
                "learning_rate": 0.03,
                "max_leaf_nodes": 25,
                "min_samples_leaf": 30,
                "l2_regularization": 5.0,
            },
            random_state=random_state,
        ),
        "CatBoost (Cat. Nativas)": NativeCategoricalModel(
            model_type="catboost",
            numeric_columns=numeric_columns,
            params={
                "iterations": 800,
                "learning_rate": 0.04,
                "depth": 6,
                "l2_leaf_reg": 6.0,
            },
            random_state=random_state,
        ),
    }

    rows: list[dict[str, object]] = []
    evaluations: dict[str, ModelEvaluation] = {}
    oof_store: dict[str, np.ndarray] = {}
    fitted_store: dict[str, Any] = {}

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        for name, spec in native_specs.items():
            oof_pred = np.zeros(len(splits.y_train), dtype=float)
            for tr_idx, va_idx in cv.split(splits.X_train):
                fold_model = clone(spec)
                fold_model.fit(splits.X_train.iloc[tr_idx], splits.y_train.iloc[tr_idx])
                oof_pred[va_idx] = fold_model.predict(splits.X_train.iloc[va_idx])

            full_model = clone(spec).fit(splits.X_train, splits.y_train)
            train_pred = full_model.predict(splits.X_train)
            val_pred = full_model.predict(splits.X_val)

            oof_r2 = round(float(r2_score(splits.y_train, oof_pred)), 4)
            train_metrics = compute_regression_metrics(splits.y_train, train_pred)
            val_metrics = compute_regression_metrics(splits.y_val, val_pred)

            rows.append(
                {
                    "Modelo": name,
                    "CV R² Média": oof_r2,
                    "Train R²": train_metrics["R²"],
                    "Val R²": val_metrics["R²"],
                    "Val MAE": val_metrics["MAE"],
                    "Val RMSE": val_metrics["RMSE"],
                    "Gap (Treino − Val)": round(train_metrics["R²"] - val_metrics["R²"], 4),
                }
            )
            evaluations[name] = ModelEvaluation(
                name=name,
                pipeline=full_model,
                y_pred=val_pred,
                metrics=val_metrics,
            )
            oof_store[name] = oof_pred
            fitted_store[name] = full_model

        for extra_name in ("XGBoost (Otimizado)", "MLP (PyTorch)", "Ridge (Otimizado)"):
            if extra_name in tuned_evaluations:
                base_pipe = tuned_evaluations[extra_name].pipeline
                jobs = 1 if extra_name == "MLP (PyTorch)" else -1
                oof_store[extra_name] = cross_val_predict(
                    clone(base_pipe), splits.X_train, splits.y_train, cv=cv, n_jobs=jobs
                )
                fitted_store[extra_name] = base_pipe

    stack_members = [
        "LightGBM (Cat. Nativas)",
        "HistGB (Cat. Nativas)",
        "CatBoost (Cat. Nativas)",
        "XGBoost (Otimizado)",
        "MLP (PyTorch)",
        "Ridge (Otimizado)",
    ]
    active_members = [m for m in stack_members if m in oof_store]
    OOF_matrix = np.column_stack([oof_store[m] for m in active_members])

    meta_learner = RidgeCV(alphas=[0.1, 1.0, 10.0, 50.0, 100.0, 500.0, 1000.0])
    meta_oof = cross_val_predict(meta_learner, OOF_matrix, splits.y_train, cv=cv)
    meta_learner.fit(OOF_matrix, splits.y_train)

    ensemble = StackingEnsembleModel(
        base_models={m: fitted_store[m] for m in active_members},
        meta_learner=meta_learner,
    )
    ens_train_pred = ensemble.predict(splits.X_train)
    ens_val_pred = ensemble.predict(splits.X_val)

    ens_oof_r2 = round(float(r2_score(splits.y_train, meta_oof)), 4)
    ens_train_metrics = compute_regression_metrics(splits.y_train, ens_train_pred)
    ens_val_metrics = compute_regression_metrics(splits.y_val, ens_val_pred)

    stack_label = "Stacking Ensemble (Multi-Família)"
    rows.append(
        {
            "Modelo": stack_label,
            "CV R² Média": ens_oof_r2,
            "Train R²": ens_train_metrics["R²"],
            "Val R²": ens_val_metrics["R²"],
            "Val MAE": ens_val_metrics["MAE"],
            "Val RMSE": ens_val_metrics["RMSE"],
            "Gap (Treino − Val)": round(ens_train_metrics["R²"] - ens_val_metrics["R²"], 4),
        }
    )
    evaluations[stack_label] = ModelEvaluation(
        name=stack_label,
        pipeline=ensemble,
        y_pred=ens_val_pred,
        metrics=ens_val_metrics,
    )

    return {
        "advanced_df": pd.DataFrame(rows),
        "advanced_evaluations": evaluations,
        "stacking_weights": ensemble.weights,
    }


def compute_empirical_noise_floor(csv_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Measure the empirical irreducible score variance within identical courses and profiles."""
    df_ref = load_cs_enade_dataset(
        csv_path=csv_path,
        columns=["CO_CURSO", "Q8", "Q23"],
    )
    overall_std = float(df_ref["NT_GER"].std())
    course_residuals = df_ref["NT_GER"] - df_ref.groupby("CO_CURSO")["NT_GER"].transform("mean")
    within_course_std = float(course_residuals.std())

    peer_groups = df_ref.groupby(["CO_CURSO", "Q8", "Q23"])["NT_GER"].agg(["count", "std"])
    peer_groups = peer_groups[peer_groups["count"] >= 5]
    within_peer_std = float(peer_groups["std"].mean())

    return pd.DataFrame(
        [
            {
                "Referência Empírica": "Desvio padrão geral da NT_GER (baseline Dummy)",
                "Dispersão (pontos)": round(overall_std, 2),
                "Observação": "Erro esperado prevendo apenas a média global",
            },
            {
                "Referência Empírica": "Desvio padrão dentro do mesmo curso (CO_CURSO)",
                "Dispersão (pontos)": round(within_course_std, 2),
                "Observação": "Variância residual mesmo conhecendo a IES/curso exato",
            },
            {
                "Referência Empírica": f"Desvio padrão entre colegas idênticos (CO_CURSO + Q8 + Q23, {len(peer_groups)} grupos n≥5)",
                "Dispersão (pontos)": round(within_peer_std, 2),
                "Observação": "Piso aproximado de ruído individual não observado (CRA/ENEM/dia da prova)",
            },
        ]
    )


def run_or_load_stage3_experiment(
    preprocessor: ColumnTransformer,
    splits: DatasetSplits,
    numeric_columns: Sequence[str],
    artifact_path: str | Path = STAGE3_ARTIFACT_PATH,
    use_cache: bool = True,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> dict[str, object]:
    """Run full Stage 3 CV, tuning, native-categorical, and Stacking suite or load cached artifacts."""
    path = Path(artifact_path)
    if use_cache and path.exists():
        return joblib.load(path)

    initial_cv_df, initial_evaluations = evaluate_models_with_cv(
        models=get_stage3_candidate_models(random_state=random_state),
        preprocessor=preprocessor,
        splits=splits,
        n_splits=n_splits,
        random_state=random_state,
    )
    tuning_bundle = tune_stage3_models(
        preprocessor=preprocessor,
        splits=splits,
        initial_cv_df=initial_cv_df,
        initial_evaluations=initial_evaluations,
        n_splits=n_splits,
        random_state=random_state,
    )
    advanced_bundle = run_advanced_techniques_and_stacking(
        splits=splits,
        numeric_columns=numeric_columns,
        tuned_evaluations=tuning_bundle["final_evaluations"],
        n_splits=n_splits,
        random_state=random_state,
    )

    combined_comparison_df = (
        pd.concat([tuning_bundle["final_comparison_df"], advanced_bundle["advanced_df"]], ignore_index=True)
        .sort_values(by="Val R²", ascending=False)
        .reset_index(drop=True)
    )
    combined_evaluations = {
        **tuning_bundle["final_evaluations"],
        **advanced_bundle["advanced_evaluations"],
    }
    champion_name = str(combined_comparison_df.iloc[0]["Modelo"])

    results = {
        "initial_cv_df": initial_cv_df,
        "initial_evaluations": initial_evaluations,
        "tuning_summary_df": tuning_bundle["tuning_summary_df"],
        "advanced_df": advanced_bundle["advanced_df"],
        "stacking_weights": advanced_bundle["stacking_weights"],
        "final_comparison_df": combined_comparison_df,
        "final_evaluations": combined_evaluations,
        "champion_name": champion_name,
        "champion_evaluation": combined_evaluations[champion_name],
        "best_single_tree_name": "LightGBM (Cat. Nativas)",
        "best_single_tree_evaluation": combined_evaluations["LightGBM (Cat. Nativas)"],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(results, path)
    return results


def evaluate_final_test_progression(
    df: pd.DataFrame,
    splits_expanded: DatasetSplits,
    stage3_results: Mapping[str, Any],
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, dict[str, ModelEvaluation]]:
    """Run the one-time definitive evaluation on X_test comparing Stage 1 -> Stage 3 champion."""
    splits_base = split_enade_dataset(
        df,
        feature_columns=BASELINE_FEATURE_COLUMNS,
        numeric_columns=BASELINE_NUMERIC_COLUMNS,
        random_state=random_state,
    )
    prep_base = build_preprocessor(
        splits_base.X_train.columns,
        numeric_columns=BASELINE_NUMERIC_COLUMNS,
        ordinal_columns=BASELINE_ORDINAL_COLUMNS,
    )

    dummy = DummyRegressor(strategy="mean").fit(splits_expanded.X_train, splits_expanded.y_train)
    rf_stage1 = Pipeline(
        [
            ("prep", prep_base),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=100,
                    max_depth=15,
                    min_samples_leaf=15,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    ).fit(splits_base.X_train, splits_base.y_train)

    ridge_stage3 = stage3_results["final_evaluations"]["Ridge (Otimizado)"].pipeline
    lgb_native = stage3_results["best_single_tree_evaluation"].pipeline
    champion = stage3_results["champion_evaluation"].pipeline
    champion_name = str(stage3_results["champion_name"])

    test_specs = [
        ("Dummy (Média — Referência)", dummy, splits_expanded.X_val, splits_expanded.X_test),
        ("Random Forest — Base (18 vars)", rf_stage1, splits_base.X_val, splits_base.X_test),
        ("Ridge Otimizado (78 vars)", ridge_stage3, splits_expanded.X_val, splits_expanded.X_test),
        ("LightGBM — Cat. Nativas (78 vars)", lgb_native, splits_expanded.X_val, splits_expanded.X_test),
        (f"Melhor Modelo — {champion_name}", champion, splits_expanded.X_val, splits_expanded.X_test),
    ]

    rows: list[dict[str, object]] = []
    evaluations: dict[str, ModelEvaluation] = {}

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        for label, model, X_val_in, X_test_in in test_specs:
            val_pred = model.predict(X_val_in)
            test_pred = model.predict(X_test_in)
            val_metrics = compute_regression_metrics(splits_expanded.y_val, val_pred)
            test_metrics = compute_regression_metrics(splits_expanded.y_test, test_pred)

            rows.append(
                {
                    "Modelo": label,
                    "Val R²": val_metrics["R²"],
                    "Teste R²": test_metrics["R²"],
                    "Δ (Teste − Val)": round(test_metrics["R²"] - val_metrics["R²"], 4),
                    "Teste MAE": test_metrics["MAE"],
                    "Teste RMSE": test_metrics["RMSE"],
                }
            )
            evaluations[label] = ModelEvaluation(
                name=label,
                pipeline=model,
                y_pred=test_pred,
                metrics=test_metrics,
            )

    return pd.DataFrame(rows), evaluations


STAGE5_CROSS_AREA_COURSES: tuple[tuple[str, str, int, int], ...] = (
    ("Ciência da Computação (2017)", "Tecnologia / Exatas", 2017, 4004),
    ("Engenharia Civil (2017)", "Engenharias", 2017, 5710),
    ("Direito (2018)", "Ciências Sociais Aplicadas", 2018, 2),
    ("Psicologia (2018)", "Ciências Humanas", 2018, 18),
    ("Medicina (2019)", "Saúde", 2019, 12),
)


def _normalize_feature_frame(
    df: pd.DataFrame,
    feature_columns: Sequence[str],
    numeric_columns: Sequence[str],
) -> pd.DataFrame:
    X = df[list(feature_columns)].copy()
    numeric_set = {c.upper() for c in numeric_columns}
    for col in X.columns:
        if col in numeric_set:
            X[col] = pd.to_numeric(X[col], errors="coerce")
        else:
            X[col] = X[col].astype("object")
            mask = X[col].notna()
            X.loc[mask, col] = X.loc[mask, col].map(normalize_category_code)
            X.loc[~mask, col] = np.nan
    return X


def run_multi_edition_cs_experiment(random_state: int = RANDOM_STATE) -> dict[str, Any]:
    """Compare single-edition (2017) vs. multi-edition (2014+2017, 2011+2014+2017) and out-of-time."""
    schema = get_consolidated_feature_schema()
    base_features = list(schema["features"])
    base_numeric = list(schema["numeric"])

    df_2011 = load_enade_edition_course(2011, CS_GROUP_CODE)
    df_2014 = load_enade_edition_course(2014, CS_GROUP_CODE)
    df_2017 = load_enade_edition_course(2017, CS_GROUP_CODE)

    editions_summary_df = pd.DataFrame(
        [
            {
                "Edição": 2011,
                "Estudantes Válidos": len(df_2011),
                "Média NT_GER": round(float(df_2011["NT_GER"].mean()), 2),
                "DP NT_GER": round(float(df_2011["NT_GER"].std()), 2),
                "Q27–Q68 (Likert 1–6)": "Indisponível (cód. 9)",
            },
            {
                "Edição": 2014,
                "Estudantes Válidos": len(df_2014),
                "Média NT_GER": round(float(df_2014["NT_GER"].mean()), 2),
                "DP NT_GER": round(float(df_2014["NT_GER"].std()), 2),
                "Q27–Q68 (Likert 1–6)": "Completo (99,9%)",
            },
            {
                "Edição": 2017,
                "Estudantes Válidos": len(df_2017),
                "Média NT_GER": round(float(df_2017["NT_GER"].mean()), 2),
                "DP NT_GER": round(float(df_2017["NT_GER"].std()), 2),
                "Q27–Q68 (Likert 1–6)": "Completo (99,0%)",
            },
        ]
    )

    splits_2017 = split_enade_dataset(
        df_2017,
        feature_columns=base_features,
        numeric_columns=base_numeric,
        random_state=random_state,
    )

    X_2014_all = _normalize_feature_frame(df_2014, base_features, base_numeric)
    y_2014_all = df_2014["NT_GER"].copy()
    X_2011_all = _normalize_feature_frame(df_2011, base_features, base_numeric)
    y_2011_all = df_2011["NT_GER"].copy()

    def with_year(X_df: pd.DataFrame, year_val: int) -> pd.DataFrame:
        out = X_df.copy()
        out["NU_ANO_ENADE"] = str(year_val)
        return out

    X_tr_2017_y = with_year(splits_2017.X_train, 2017)
    X_te_2017_y = with_year(splits_2017.X_test, 2017)
    X_2014_y = with_year(X_2014_all, 2014)
    X_2011_y = with_year(X_2011_all, 2011)

    scenarios = [
        (
            "1. Somente 2017 (Referência)",
            splits_2017.X_train,
            splits_2017.y_train,
            splits_2017.X_test,
            base_numeric,
        ),
        (
            "2. Multi-Edição (2014 + 2017)",
            pd.concat([X_2014_y, X_tr_2017_y], ignore_index=True),
            pd.concat([y_2014_all, splits_2017.y_train], ignore_index=True),
            X_te_2017_y,
            base_numeric,
        ),
        (
            "3. Todas as Edições (2011 + 2014 + 2017)",
            pd.concat([X_2011_y, X_2014_y, X_tr_2017_y], ignore_index=True),
            pd.concat([y_2011_all, y_2014_all, splits_2017.y_train], ignore_index=True),
            X_te_2017_y,
            base_numeric,
        ),
        (
            "4. Out-of-Time (Só 2014 → Teste 2017)",
            X_2014_all,
            y_2014_all,
            splits_2017.X_test,
            base_numeric,
        ),
    ]

    lgb_params = {
        "n_estimators": 500,
        "learning_rate": 0.02,
        "num_leaves": 31,
        "min_child_samples": 40,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.85,
        "reg_lambda": 5.0,
    }

    rows: list[dict[str, object]] = []
    multi_evaluations: dict[str, ModelEvaluation] = {}
    baseline_r2: float | None = None

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        for label, X_tr, y_tr, X_te, num_cols in scenarios:
            model = NativeCategoricalModel(
                model_type="lightgbm",
                numeric_columns=num_cols,
                params=lgb_params,
                random_state=random_state,
            )
            model.fit(X_tr, y_tr)
            preds = model.predict(X_te)
            metrics = compute_regression_metrics(splits_2017.y_test, preds)
            if baseline_r2 is None:
                baseline_r2 = metrics["R²"]
            rows.append(
                {
                    "Cenário de Treino (Avaliado no Teste 2017)": label,
                    "Registros de Treino": int(len(X_tr)),
                    "Teste 2017 R²": metrics["R²"],
                    "Δ R² vs. Só 2017": round(metrics["R²"] - baseline_r2, 4),
                    "Teste 2017 MAE": metrics["MAE"],
                    "Teste 2017 RMSE": metrics["RMSE"],
                }
            )
            multi_evaluations[label] = ModelEvaluation(
                name=label,
                pipeline=None,  # type: ignore[arg-type]
                y_pred=np.asarray(preds, dtype=float),
                metrics=metrics,
            )

    return {
        "editions_summary_df": editions_summary_df,
        "multi_edition_df": pd.DataFrame(rows),
        "y_test_2017": splits_2017.y_test.to_numpy(dtype=float),
        "multi_evaluations": multi_evaluations,
    }


def run_cross_area_course_experiments(
    courses: Sequence[tuple[str, str, int, int]] = STAGE5_CROSS_AREA_COURSES,
    random_state: int = RANDOM_STATE,
    plot_sample_limit: int = 2000,
) -> dict[str, Any]:
    """Train Ridge and Native LightGBM separately across courses from distinct knowledge areas."""
    schema = get_consolidated_feature_schema()
    features = list(schema["features"])
    numeric = list(schema["numeric"])
    ordinal = list(schema["ordinal"])

    lgb_params = {
        "n_estimators": 500,
        "learning_rate": 0.02,
        "num_leaves": 31,
        "min_child_samples": 40,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.85,
        "reg_lambda": 5.0,
    }

    rows: list[dict[str, object]] = []
    cross_area_predictions: dict[str, dict[str, Any]] = {}
    rng = np.random.default_rng(random_state)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        for course_label, area_name, year, co_grupo in courses:
            df_c = load_enade_edition_course(year, co_grupo)
            splits_c = split_enade_dataset(
                df_c,
                feature_columns=features,
                numeric_columns=numeric,
                random_state=random_state,
            )

            prep_c = build_preprocessor(
                splits_c.X_train.columns,
                numeric_columns=numeric,
                ordinal_columns=ordinal,
            )
            ridge_pipe = Pipeline([("prep", prep_c), ("model", Ridge(alpha=100.0))])
            ridge_pipe.fit(splits_c.X_train, splits_c.y_train)
            ridge_metrics = compute_regression_metrics(
                splits_c.y_test, ridge_pipe.predict(splits_c.X_test)
            )

            lgb_native = NativeCategoricalModel(
                model_type="lightgbm",
                numeric_columns=numeric,
                params=lgb_params,
                random_state=random_state,
            )
            lgb_native.fit(splits_c.X_train, splits_c.y_train)
            lgb_pred = np.asarray(lgb_native.predict(splits_c.X_test), dtype=float)
            y_test_arr = splits_c.y_test.to_numpy(dtype=float)
            lgb_metrics = compute_regression_metrics(y_test_arr, lgb_pred)

            full_residuals = y_test_arr - lgb_pred
            if len(y_test_arr) > plot_sample_limit:
                sample_idx = np.sort(rng.choice(len(y_test_arr), size=plot_sample_limit, replace=False))
                y_true_plot = y_test_arr[sample_idx]
                y_pred_plot = lgb_pred[sample_idx]
            else:
                y_true_plot = y_test_arr
                y_pred_plot = lgb_pred

            cross_area_predictions[course_label] = {
                "y_true": y_true_plot,
                "y_pred": y_pred_plot,
                "residuals_mean": float(full_residuals.mean()),
                "residuals_std": float(full_residuals.std()),
                "metrics": lgb_metrics,
                "n_test": int(len(y_test_arr)),
            }

            rows.append(
                {
                    "Curso (Edição)": course_label,
                    "Área": area_name,
                    "Estudantes": int(len(df_c)),
                    "Média NT_GER": round(float(df_c["NT_GER"].mean()), 2),
                    "DP NT_GER": round(float(df_c["NT_GER"].std()), 2),
                    "Ridge R² (Teste)": ridge_metrics["R²"],
                    "LightGBM R² (Teste)": lgb_metrics["R²"],
                    "LightGBM MAE": lgb_metrics["MAE"],
                    "LightGBM RMSE": lgb_metrics["RMSE"],
                }
            )

    return {
        "cross_area_df": pd.DataFrame(rows),
        "cross_area_predictions": cross_area_predictions,
    }


def compute_course_editions_history(
    courses: Sequence[tuple[str, str, int, int]] = STAGE5_CROSS_AREA_COURSES,
    zip_path: str | Path = DEFAULT_ZIP_PATH,
) -> pd.DataFrame:
    """Compute NT_GER mean, std, median, and sample size across all 2009-2019 editions per course."""
    import zipfile

    group_meta = {
        co_grupo: (course_label.split(" (")[0].strip(), area_name)
        for course_label, area_name, _, co_grupo in courses
    }
    target_groups = set(group_meta.keys())
    rows: list[dict[str, object]] = []

    with zipfile.ZipFile(zip_path) as zf:
        for year in range(2009, 2020):
            member = f"SoU_enade/SoU_enade_{year}/SoU_enade_{year}.csv"
            if member not in zf.namelist():
                continue
            with zf.open(member) as stream:
                df_y = pd.read_csv(
                    stream,
                    sep=";",
                    encoding="latin1",
                    usecols=["co_grupo", "tp_pres", "nt_ger"],
                    na_values=["*", "SI"],
                    low_memory=False,
                )
            df_y["nt_ger"] = pd.to_numeric(
                df_y["nt_ger"].astype(str).str.replace(",", ".", regex=False),
                errors="coerce",
            )
            valid = df_y[
                (df_y["co_grupo"].isin(target_groups))
                & (df_y["tp_pres"] == 555)
                & (df_y["nt_ger"].notna())
            ]
            for co_grupo, grp in valid.groupby("co_grupo"):
                course_name, area_name = group_meta[int(co_grupo)]
                rows.append(
                    {
                        "Curso": course_name,
                        "Área": area_name,
                        "CO_GRUPO": int(co_grupo),
                        "Edição": int(year),
                        "Estudantes": int(len(grp)),
                        "Média NT_GER": round(float(grp["nt_ger"].mean()), 2),
                        "DP NT_GER": round(float(grp["nt_ger"].std()), 2),
                        "Mediana NT_GER": round(float(grp["nt_ger"].median()), 2),
                    }
                )

    return pd.DataFrame(rows).sort_values(["Curso", "Edição"]).reset_index(drop=True)


def run_cs_classification_experiment(random_state: int = RANDOM_STATE) -> dict[str, Any]:
    """Reframe CC 2017 prediction as binary classification ('Bom' vs. 'Ruim') using train quantiles."""
    from lightgbm import LGBMClassifier

    df_cs = load_enade_edition_course(2017, CS_GROUP_CODE)
    schema = get_consolidated_feature_schema()
    splits = split_enade_dataset(
        df_cs,
        feature_columns=schema["features"],
        numeric_columns=schema["numeric"],
        random_state=random_state,
    )
    prep = build_preprocessor(
        splits.X_train.columns,
        numeric_columns=schema["numeric"],
        ordinal_columns=schema["ordinal"],
    )
    X_tr_nat, X_te_nat, _ = prepare_native_categorical_frames(
        splits.X_train, splits.X_test, schema["numeric"]
    )

    q25 = float(splits.y_train.quantile(0.25))
    q50 = float(splits.y_train.quantile(0.50))
    q75 = float(splits.y_train.quantile(0.75))

    scenarios = [
        (
            f"Mediana (≥ {q50:.1f} vs. < {q50:.1f})",
            (splits.y_train >= q50).astype(int),
            (splits.y_test >= q50).astype(int),
            np.ones(len(splits.y_train), dtype=bool),
            np.ones(len(splits.y_test), dtype=bool),
            ["Abaixo da Mediana", "Acima da Mediana"],
        ),
        (
            f"Alto Desempenho / Top 25% (≥ {q75:.1f})",
            (splits.y_train >= q75).astype(int),
            (splits.y_test >= q75).astype(int),
            np.ones(len(splits.y_train), dtype=bool),
            np.ones(len(splits.y_test), dtype=bool),
            ["Demais (75%)", "Top 25%"],
        ),
        (
            f"Extremos: Top 25% (≥ {q75:.1f}) vs. Bottom 25% (≤ {q25:.1f})",
            (splits.y_train >= q75).astype(int),
            (splits.y_test >= q75).astype(int),
            ((splits.y_train >= q75) | (splits.y_train <= q25)).to_numpy(),
            ((splits.y_test >= q75) | (splits.y_test <= q25)).to_numpy(),
            ["Bottom 25% (Ruim)", "Top 25% (Bom)"],
        ),
    ]

    rows: list[dict[str, object]] = []
    details_by_scenario: dict[str, dict[str, Any]] = {}

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        for scen_label, y_tr_bin, y_te_bin, tr_mask, te_mask, class_names in scenarios:
            lr_pipe = Pipeline(
                [
                    ("prep", clone(prep)),
                    ("model", LogisticRegression(C=0.1, max_iter=1000, random_state=random_state)),
                ]
            )
            lr_pipe.fit(splits.X_train.iloc[tr_mask], y_tr_bin.iloc[tr_mask])
            lr_prob = lr_pipe.predict_proba(splits.X_test.iloc[te_mask])[:, 1]
            lr_pred = (lr_prob >= 0.5).astype(int)

            lgb_clf = LGBMClassifier(
                n_estimators=400,
                learning_rate=0.025,
                num_leaves=31,
                min_child_samples=40,
                subsample=0.85,
                subsample_freq=1,
                colsample_bytree=0.85,
                reg_lambda=5.0,
                random_state=random_state,
                n_jobs=-1,
                verbose=-1,
            )
            lgb_clf.fit(X_tr_nat.iloc[tr_mask], y_tr_bin.iloc[tr_mask])
            lgb_prob = lgb_clf.predict_proba(X_te_nat.iloc[te_mask])[:, 1]
            lgb_pred = (lgb_prob >= 0.5).astype(int)

            y_true_sub = y_te_bin.iloc[te_mask].to_numpy(dtype=int)
            for mname, y_p, y_pr in (
                ("Regressão Logística (L2)", lr_pred, lr_prob),
                ("LightGBM (Cat. Nativas)", lgb_pred, lgb_prob),
            ):
                rows.append(
                    {
                        "Cenário": scen_label,
                        "Modelo": mname,
                        "Teste (n)": int(len(y_true_sub)),
                        "Acurácia": round(float(accuracy_score(y_true_sub, y_p)), 4),
                        "Precisão": round(float(precision_score(y_true_sub, y_p)), 4),
                        "Recall": round(float(recall_score(y_true_sub, y_p)), 4),
                        "F1-Score": round(float(f1_score(y_true_sub, y_p)), 4),
                        "ROC-AUC": round(float(roc_auc_score(y_true_sub, y_pr)), 4),
                    }
                )

            fpr_lr, tpr_lr, _ = roc_curve(y_true_sub, lr_prob)
            fpr_lgb, tpr_lgb, _ = roc_curve(y_true_sub, lgb_prob)
            cm_lgb = confusion_matrix(y_true_sub, lgb_pred)

            details_by_scenario[scen_label] = {
                "class_names": class_names,
                "fpr_lr": fpr_lr,
                "tpr_lr": tpr_lr,
                "auc_lr": float(roc_auc_score(y_true_sub, lr_prob)),
                "fpr_lgb": fpr_lgb,
                "tpr_lgb": tpr_lgb,
                "auc_lgb": float(roc_auc_score(y_true_sub, lgb_prob)),
                "cm_lgb": cm_lgb,
                "acc_lgb": float(accuracy_score(y_true_sub, lgb_pred)),
                "f1_lgb": float(f1_score(y_true_sub, lgb_pred)),
            }

    return {
        "thresholds": {"q25": round(q25, 2), "q50": round(q50, 2), "q75": round(q75, 2)},
        "metrics_df": pd.DataFrame(rows),
        "details_by_scenario": details_by_scenario,
    }


def run_or_load_stage5_experiments(
    artifact_path: str | Path = STAGE5_ARTIFACT_PATH,
    use_cache: bool = True,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Run Stage 5 multi-edition, cross-area, historical, and classification experiments or load cache."""
    path = Path(artifact_path)
    if use_cache and path.exists():
        cached = joblib.load(path)
        updated = False
        if "editions_history_df" not in cached:
            cached["editions_history_df"] = compute_course_editions_history()
            updated = True
        if "classification_bundle" not in cached:
            cached["classification_bundle"] = run_cs_classification_experiment(random_state=random_state)
            updated = True
        if "shap_top_by_course" in cached:
            cached.pop("shap_top_by_course", None)
            updated = True
        if "cross_area_df" in cached and "Top 3 SHAP" in cached["cross_area_df"].columns:
            cached["cross_area_df"] = cached["cross_area_df"].drop(columns=["Top 3 SHAP"])
            updated = True
        if updated:
            joblib.dump(cached, path)
        return cached

    multi_bundle = run_multi_edition_cs_experiment(random_state=random_state)
    cross_bundle = run_cross_area_course_experiments(random_state=random_state)
    history_df = compute_course_editions_history()
    clf_bundle = run_cs_classification_experiment(random_state=random_state)
    results = {
        **multi_bundle,
        **cross_bundle,
        "editions_history_df": history_df,
        "classification_bundle": clf_bundle,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(results, path)
    return results
