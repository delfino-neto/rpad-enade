"""Leakage-free preprocessing pipelines and feature schemas using strictly original ENADE features."""

from __future__ import annotations

from typing import Sequence

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.data_loader import (
    ACADEMIC_CORE_COLUMNS,
    ACADEMIC_EXTRA_COLUMNS,
    BASELINE_FEATURE_COLUMNS,
    BASELINE_NUMERIC_COLUMNS,
    BASELINE_ORDINAL_COLUMNS,
    COMPLEMENTARY_SOCIO_COLUMNS,
    EXPANDED_ORDINAL_COLUMNS,
    PERCEPTION_QUESTION_COLUMNS,
)

ORDINAL_CATEGORY_ORDER: dict[str, list[str]] = {
    "Q4": ["A", "B", "C", "D", "E", "F"],
    "Q5": ["A", "B", "C", "D", "E", "F"],
    "Q7": ["A", "B", "C", "D", "E", "F", "G", "H"],
    "Q8": ["A", "B", "C", "D", "E", "F", "G"],
    "Q10": ["A", "B", "C", "D", "E"],
    "Q22": ["A", "B", "C", "D", "E"],
    "Q23": ["A", "B", "C", "D", "E"],
}

CONSOLIDATED_SET_NAME = "4. Conjunto Completo (Todas Q1–Q68 + Acadêmicas)"


def get_stage2_feature_sets() -> dict[str, dict[str, tuple[str, ...]]]:
    """Return progressive original-data feature sets for controlled Stage 2 A/B validation experiments."""
    base_clean = tuple(c for c in BASELINE_FEATURE_COLUMNS if c != "TP_MODALIDADE")
    return {
        "1. Conjunto Base (18 vars)": {
            "features": BASELINE_FEATURE_COLUMNS,
            "numeric": BASELINE_NUMERIC_COLUMNS,
            "ordinal": BASELINE_ORDINAL_COLUMNS,
        },
        "2. Base + Acadêmicas (ANO_IN_GRAD, Org., Gratuito)": {
            "features": (*base_clean, *ACADEMIC_CORE_COLUMNS),
            "numeric": (*BASELINE_NUMERIC_COLUMNS, "ANO_IN_GRAD"),
            "ordinal": BASELINE_ORDINAL_COLUMNS,
        },
        "3. + Percepção do Curso (Q27–Q68 limpas)": {
            "features": (*base_clean, *ACADEMIC_CORE_COLUMNS, *PERCEPTION_QUESTION_COLUMNS),
            "numeric": (*BASELINE_NUMERIC_COLUMNS, "ANO_IN_GRAD", *PERCEPTION_QUESTION_COLUMNS),
            "ordinal": BASELINE_ORDINAL_COLUMNS,
        },
        CONSOLIDATED_SET_NAME: {
            "features": (
                *base_clean,
                *ACADEMIC_EXTRA_COLUMNS,
                *COMPLEMENTARY_SOCIO_COLUMNS,
                *PERCEPTION_QUESTION_COLUMNS,
            ),
            "numeric": (
                *BASELINE_NUMERIC_COLUMNS,
                "ANO_IN_GRAD",
                "NU_CARGA_HORARIA",
                *PERCEPTION_QUESTION_COLUMNS,
            ),
            "ordinal": EXPANDED_ORDINAL_COLUMNS,
        },
    }


def get_consolidated_feature_schema() -> dict[str, tuple[str, ...]]:
    """Return the consolidated original-data feature schema shared across Stages 2, 3, and 4."""
    return get_stage2_feature_sets()[CONSOLIDATED_SET_NAME]


def build_preprocessor(
    feature_columns: Sequence[str],
    numeric_columns: Sequence[str] = BASELINE_NUMERIC_COLUMNS,
    ordinal_columns: Sequence[str] = BASELINE_ORDINAL_COLUMNS,
) -> ColumnTransformer:
    """Build an unfitted ColumnTransformer with imputation, scaling, and categorical encoding."""
    feature_list = list(feature_columns)
    num_cols = [c for c in numeric_columns if c in feature_list]
    ord_cols = [c for c in ordinal_columns if c in feature_list]
    nom_cols = [c for c in feature_list if c not in num_cols and c not in ord_cols]

    transformers: list[tuple[str, Pipeline, list[str]]] = []

    if num_cols:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            )
        )

    if ord_cols:
        explicit_categories = (
            [ORDINAL_CATEGORY_ORDER[c] for c in ord_cols]
            if all(c in ORDINAL_CATEGORY_ORDER for c in ord_cols)
            else "auto"
        )
        transformers.append(
            (
                "ord",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OrdinalEncoder(
                                categories=explicit_categories,
                                handle_unknown="use_encoded_value",
                                unknown_value=-1,
                            ),
                        ),
                    ]
                ),
                ord_cols,
            )
        )

    if nom_cols:
        transformers.append(
            (
                "nom",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                nom_cols,
            )
        )

    return ColumnTransformer(transformers=transformers)


def prepare_native_categorical_frames(
    X_train: pd.DataFrame,
    X_eval: pd.DataFrame,
    numeric_columns: Sequence[str],
    as_string: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Format categorical columns strictly from X_train categories for native tree learners."""
    numeric_set = {c.upper() for c in numeric_columns}
    cat_cols = [c for c in X_train.columns if c.upper() not in numeric_set]

    X_tr = X_train.copy()
    X_ev = X_eval.copy()

    for col in cat_cols:
        tr_clean = X_tr[col].fillna("MISSING").astype(str)
        ev_clean = X_ev[col].fillna("MISSING").astype(str)
        if as_string:
            X_tr[col] = tr_clean
            X_ev[col] = ev_clean
        else:
            categories = sorted(tr_clean.unique().tolist())
            X_tr[col] = pd.Categorical(tr_clean, categories=categories)
            X_ev[col] = pd.Categorical(ev_clean, categories=categories)

    return X_tr, X_ev, cat_cols
