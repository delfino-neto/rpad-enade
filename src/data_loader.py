"""Loading, filtering, leakage-safe preparation, and deterministic splitting for ENADE 2017 data."""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.dictionaries import LEAKAGE_SCORE_COLUMNS, normalize_category_code

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "sou_enade_2017.csv"
DEFAULT_ZIP_PATH = Path(__file__).resolve().parent.parent / "data" / "SoU_enade.zip"
RANDOM_STATE = 42
ENADE_YEAR = 2017
CS_GROUP_CODE = 4004
VALID_PRESENCE_CODE = 555
TARGET_COLUMN = "NT_GER"

METADATA_FILTER_COLUMNS: tuple[str, ...] = (
    "NU_ANO_ENADE",
    "CO_GRUPO",
    "TP_PRES",
)

BASELINE_NUMERIC_COLUMNS: tuple[str, ...] = ("NU_IDADE",)

BASELINE_ORDINAL_COLUMNS: tuple[str, ...] = ("Q4", "Q5", "Q8", "Q10", "Q23")

BASELINE_FEATURE_COLUMNS: tuple[str, ...] = (
    "TP_CATEGORIA_ADMINISTRATIVA_IES",
    "TP_MODALIDADE",
    "CO_REGIAO_CURSO",
    "IN_CAPITAL_CURSO",
    "NU_IDADE",
    "TP_SEXO",
    "Q1",
    "Q2",
    "Q4",
    "Q5",
    "Q8",
    "Q10",
    "Q11",
    "Q12",
    "Q15",
    "Q17",
    "Q21",
    "Q23",
)

BASELINE_READ_COLUMNS: tuple[str, ...] = (
    *METADATA_FILTER_COLUMNS,
    TARGET_COLUMN,
    *BASELINE_FEATURE_COLUMNS,
)

ACADEMIC_CORE_COLUMNS: tuple[str, ...] = (
    "ANO_IN_GRAD",
    "TP_ORGANIZACAO_ACADEMICA_IES",
    "IN_GRATUITO",
)

ACADEMIC_EXTRA_COLUMNS: tuple[str, ...] = (
    *ACADEMIC_CORE_COLUMNS,
    "NU_CARGA_HORARIA",
    "SIGLA_UF_CURSO",
)

COMPLEMENTARY_SOCIO_COLUMNS: tuple[str, ...] = (
    "Q3",
    "Q6",
    "Q7",
    "Q9",
    "Q13",
    "Q14",
    "Q16",
    "Q18",
    "Q19",
    "Q20",
    "Q22",
    "Q24",
    "Q25",
    "Q26",
)

PERCEPTION_QUESTION_COLUMNS: tuple[str, ...] = tuple(f"Q{i}" for i in range(27, 69))

EXPANDED_ORDINAL_COLUMNS: tuple[str, ...] = ("Q4", "Q5", "Q7", "Q8", "Q10", "Q22", "Q23")

EXPANDED_READ_COLUMNS: tuple[str, ...] = tuple(
    dict.fromkeys(
        (
            *METADATA_FILTER_COLUMNS,
            TARGET_COLUMN,
            *BASELINE_FEATURE_COLUMNS,
            *ACADEMIC_EXTRA_COLUMNS,
            *COMPLEMENTARY_SOCIO_COLUMNS,
            *PERCEPTION_QUESTION_COLUMNS,
        )
    )
)


@dataclass(frozen=True)
class DatasetSplits:
    """Container for leakage-free 70/15/15 train, validation, and test splits."""

    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series

    def summary(self) -> pd.DataFrame:
        """Return a summary table with sample counts, proportions, and target statistics."""
        total = len(self.y_train) + len(self.y_val) + len(self.y_test)
        rows = []
        for split_name, y_split in (
            ("Treino", self.y_train),
            ("Validação", self.y_val),
            ("Teste (hold-out)", self.y_test),
        ):
            rows.append(
                {
                    "Partição": split_name,
                    "Registros": len(y_split),
                    "Proporção (%)": round(100.0 * len(y_split) / total, 1),
                    "Média NT_GER": round(float(y_split.mean()), 2),
                    "Desvio Padrão": round(float(y_split.std()), 2),
                }
            )
        return pd.DataFrame(rows)


def _parse_brazilian_decimal(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.astype(str).str.replace(",", ".", regex=False), errors="coerce")


def load_raw_dataset_overview(csv_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Inspect the raw SoU_Ciência 2017 CSV and build the record filtering funnel."""
    path = Path(csv_path)
    total_columns = len(pd.read_csv(path, sep=";", encoding="latin1", nrows=0).columns)
    funnel_cols = [c.lower() for c in (*METADATA_FILTER_COLUMNS, TARGET_COLUMN)]

    raw_df = pd.read_csv(
        path,
        sep=";",
        encoding="latin1",
        usecols=funnel_cols,
        na_values=["*", "SI"],
        low_memory=False,
    )
    raw_df.columns = raw_df.columns.str.upper()
    raw_df[TARGET_COLUMN] = _parse_brazilian_decimal(raw_df[TARGET_COLUMN])

    is_year = raw_df["NU_ANO_ENADE"] == ENADE_YEAR
    is_cs = is_year & (raw_df["CO_GRUPO"] == CS_GROUP_CODE)
    is_present = is_cs & (raw_df["TP_PRES"] == VALID_PRESENCE_CODE)
    is_valid_score = is_present & raw_df[TARGET_COLUMN].notna()

    return pd.DataFrame(
        [
            {"Filtro Aplicado": f"Base bruta SoU_Ciência 2017 ({total_columns} colunas)", "Registros": int(len(raw_df))},
            {"Filtro Aplicado": "Ciência da Computação — Bacharelado (CO_GRUPO == 4004)", "Registros": int(is_cs.sum())},
            {"Filtro Aplicado": "Presença válida na prova (TP_PRES == 555)", "Registros": int(is_present.sum())},
            {"Filtro Aplicado": "Nota geral preenchida (NT_GER válida)", "Registros": int(is_valid_score.sum())},
        ]
    )


def load_cs_enade_dataset(
    csv_path: str | Path = DEFAULT_DATA_PATH,
    columns: Sequence[str] | None = BASELINE_READ_COLUMNS,
) -> pd.DataFrame:
    """Load and filter the ENADE 2017 Computer Science dataset with standardized schema."""
    path = Path(csv_path)
    usecols: list[str] | None = None
    if columns is not None:
        required = {c.lower() for c in (*METADATA_FILTER_COLUMNS, TARGET_COLUMN)}
        requested = {c.lower() for c in columns}
        usecols = sorted(required | requested)

    df = pd.read_csv(
        path,
        sep=";",
        encoding="latin1",
        usecols=usecols,
        na_values=["*", "SI"],
        low_memory=False,
    )
    df.columns = df.columns.str.upper()
    df[TARGET_COLUMN] = _parse_brazilian_decimal(df[TARGET_COLUMN])

    filtered_df = df[
        (df["NU_ANO_ENADE"] == ENADE_YEAR)
        & (df["CO_GRUPO"] == CS_GROUP_CODE)
        & (df["TP_PRES"] == VALID_PRESENCE_CODE)
        & (df[TARGET_COLUMN].notna())
    ].copy()

    if columns is not None:
        ordered_cols = [c.upper() for c in columns if c.upper() in filtered_df.columns]
        remaining_cols = [c for c in filtered_df.columns if c not in ordered_cols]
        filtered_df = filtered_df[ordered_cols + remaining_cols]

    return filtered_df.reset_index(drop=True)


def load_expanded_cs_enade_dataset(
    csv_path: str | Path = DEFAULT_DATA_PATH,
    clean_likert: bool = True,
) -> pd.DataFrame:
    """Load CS 2017 dataset with academic, complementary socioeconomic, and Q27-Q68 perception items."""
    df = load_cs_enade_dataset(csv_path=csv_path, columns=EXPANDED_READ_COLUMNS)
    if clean_likert:
        for col in PERCEPTION_QUESTION_COLUMNS:
            if col in df.columns:
                numeric_vals = pd.to_numeric(df[col], errors="coerce")
                df[col] = numeric_vals.where(numeric_vals.between(1, 6), np.nan)
    return df


def load_enade_edition_course(
    year: int,
    co_grupo: int,
    zip_path: str | Path = DEFAULT_ZIP_PATH,
    columns: Sequence[str] = EXPANDED_READ_COLUMNS,
    clean_likert: bool = True,
) -> pd.DataFrame:
    """Load any ENADE year (2009-2019) and course group directly from SoU_enade.zip."""
    required = {c.lower() for c in (*METADATA_FILTER_COLUMNS, TARGET_COLUMN)}
    requested = {c.lower() for c in columns}
    usecols = sorted(required | requested)

    if year == ENADE_YEAR and DEFAULT_DATA_PATH.exists():
        df = pd.read_csv(
            DEFAULT_DATA_PATH,
            sep=";",
            encoding="latin1",
            usecols=usecols,
            na_values=["*", "SI"],
            low_memory=False,
        )
    else:
        member = f"SoU_enade/SoU_enade_{year}/SoU_enade_{year}.csv"
        with zipfile.ZipFile(zip_path) as zf:
            with zf.open(member) as stream:
                df = pd.read_csv(
                    stream,
                    sep=";",
                    encoding="latin1",
                    usecols=usecols,
                    na_values=["*", "SI"],
                    low_memory=False,
                )

    df.columns = df.columns.str.upper()
    df[TARGET_COLUMN] = _parse_brazilian_decimal(df[TARGET_COLUMN])

    filtered = df[
        (df["NU_ANO_ENADE"] == year)
        & (df["CO_GRUPO"] == co_grupo)
        & (df["TP_PRES"] == VALID_PRESENCE_CODE)
        & (df[TARGET_COLUMN].notna())
    ].copy()

    if clean_likert:
        for col in PERCEPTION_QUESTION_COLUMNS:
            if col in filtered.columns:
                numeric_vals = pd.to_numeric(filtered[col], errors="coerce")
                filtered[col] = numeric_vals.where(numeric_vals.between(1, 6), np.nan)

    ordered_cols = [c.upper() for c in columns if c.upper() in filtered.columns]
    remaining_cols = [c for c in filtered.columns if c not in ordered_cols]
    return filtered[ordered_cols + remaining_cols].reset_index(drop=True)


def split_enade_dataset(
    df: pd.DataFrame,
    feature_columns: Sequence[str] | None = None,
    numeric_columns: Sequence[str] = BASELINE_NUMERIC_COLUMNS,
    random_state: int = RANDOM_STATE,
) -> DatasetSplits:
    """Remove leakage/metadata columns, normalize categorical codes, and split 70/15/15."""
    forbidden = set(LEAKAGE_SCORE_COLUMNS) | set(METADATA_FILTER_COLUMNS)

    if feature_columns is not None:
        requested_upper = [c.upper() for c in feature_columns]
        leaked = [c for c in requested_upper if c in LEAKAGE_SCORE_COLUMNS]
        if leaked:
            raise ValueError(f"Score columns cannot be used as features (data leakage): {leaked}")
        selected_features = [c for c in requested_upper if c in df.columns and c not in forbidden]
    else:
        selected_features = [c for c in df.columns if c not in forbidden]

    X = df[selected_features].copy()
    y = df[TARGET_COLUMN].copy()

    numeric_set = {c.upper() for c in numeric_columns}
    for col in X.columns:
        if col in numeric_set:
            X[col] = pd.to_numeric(X[col], errors="coerce")
        else:
            X[col] = X[col].astype("object")
            non_null_mask = X[col].notna()
            X.loc[non_null_mask, col] = X.loc[non_null_mask, col].map(normalize_category_code)
            X.loc[~non_null_mask, col] = np.nan

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=random_state
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=random_state
    )

    return DatasetSplits(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
    )
