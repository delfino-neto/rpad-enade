"""Interactive pure-Plotly visualizations compatible with local Jupyter, VS Code, and Colab."""

from __future__ import annotations

import json
import uuid
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.io._base_renderers import ExternalRenderer
from plotly.subplots import make_subplots

from src.dictionaries import (
    CATEGORY_LABELS,
    format_category_label,
    format_plotly_title,
    get_column_description,
    get_short_feature_label,
    normalize_category_code,
)
from src.modeling import ModelEvaluation

PRIMARY_COLOR = "#2563EB"
ACCENT_COLOR = "#F97316"
REFERENCE_COLOR = "#DC2626"
PLOTLY_TEMPLATE = "plotly_white"
PLOTLY_CDN_URL = "https://cdn.plot.ly/plotly-2.35.2.min.js"


class _EnadeUniversalRenderer(ExternalRenderer):
    """Dual renderer: static PNG fallback for GitHub + interactive Plotly HTML for Jupyter/Colab."""

    def render(self, fig_dict: dict[str, object]) -> None:
        from IPython.display import display

        layout = fig_dict.get("layout") if isinstance(fig_dict.get("layout"), dict) else {}
        width = int(layout.get("width") or 1050)
        height = int(layout.get("height") or 480)

        try:
            import io
            from PIL import Image

            raw_png = pio.to_image(fig_dict, format="png", width=width, height=height, scale=1.0)
            img = Image.open(io.BytesIO(raw_png)).convert("RGB").quantize(colors=128, method=Image.Quantize.FASTOCTREE)
            buf = io.BytesIO()
            img.save(buf, format="PNG", optimize=True)
            display({"image/png": buf.getvalue()}, raw=True)
        except Exception:
            pass

        div_id = f"plotly-{uuid.uuid4().hex}"
        fig_json = pio.to_json(fig_dict, validate=False, remove_uids=False).replace("</", "<\\/")
        html = (
            f'<div id="{div_id}" class="plotly-graph-div" style="width:100%;"></div>\n'
            '<script type="text/javascript">\n'
            "(function() {\n"
            f"  var divId = {json.dumps(div_id)};\n"
            f"  var plotHeight = {height};\n"
            f"  var fig = {fig_json};\n"
            "  function hideFallbackPng(el) {\n"
            "    var node = el;\n"
            "    for (var i = 0; i < 6 && node; i++) {\n"
            "      var prev = node.previousElementSibling;\n"
            "      if (prev && prev.querySelector && prev.querySelector('img')) {\n"
            "        prev.style.display = 'none';\n"
            "        return;\n"
            "      }\n"
            "      node = node.parentElement;\n"
            "    }\n"
            "  }\n"
            "  function draw() {\n"
            "    var el = document.getElementById(divId);\n"
            "    if (!el || !window.Plotly) return;\n"
            "    el.style.height = plotHeight + 'px';\n"
            "    window.Plotly.newPlot(el, fig.data || [], fig.layout || {}, {responsive: true}).then(function() {\n"
            "      hideFallbackPng(el);\n"
            "      if (fig.frames && fig.frames.length) {\n"
            "        window.Plotly.addFrames(el, fig.frames);\n"
            "      }\n"
            "    });\n"
            "  }\n"
            "  if (window.Plotly) {\n"
            "    draw();\n"
            "  } else {\n"
            "    window._enadePlotlyQueue = window._enadePlotlyQueue || [];\n"
            "    window._enadePlotlyQueue.push(draw);\n"
            "    if (!window._enadePlotlyLoading) {\n"
            "      window._enadePlotlyLoading = true;\n"
            '      var s = document.createElement("script");\n'
            f"      s.src = {json.dumps(PLOTLY_CDN_URL)};\n"
            '      s.charset = "utf-8";\n'
            "      s.onload = function() {\n"
            "        var q = window._enadePlotlyQueue || [];\n"
            "        window._enadePlotlyQueue = [];\n"
            "        q.forEach(function(fn) { try { fn(); } catch (e) { console.error(e); } });\n"
            "      };\n"
            "      document.head.appendChild(s);\n"
            "    }\n"
            "  }\n"
            "})();\n"
            "</script>"
        )
        display({"text/html": html}, raw=True)


def _configure_plotly_renderer() -> None:
    """Register the universal renderer so Plotly charts render on GitHub, JupyterLab 4, Notebook 7, and Colab."""
    pio.renderers["enade_universal"] = _EnadeUniversalRenderer()
    pio.renderers.default = "enade_universal"


_configure_plotly_renderer()


def plot_target_distribution(
    y: pd.Series,
    title: str = "Distribuição da Nota Geral (NT_GER) — CC 2017",
) -> go.Figure:
    """Plot an interactive histogram with mean, ±1 std band, median, and summary stats."""
    mean_val = float(y.mean())
    std_val = float(y.std())
    median_val = float(y.median())
    q25 = float(y.quantile(0.25))
    q75 = float(y.quantile(0.75))

    fig = go.Figure()
    fig.add_vrect(
        x0=max(0.0, mean_val - std_val),
        x1=min(100.0, mean_val + std_val),
        fillcolor="rgba(37, 99, 235, 0.08)",
        line_width=0,
        annotation_text="±1 DP",
        annotation_position="top left",
        annotation_font=dict(size=11, color="#1D4ED8"),
    )
    fig.add_trace(
        go.Histogram(
            x=y,
            nbinsx=40,
            marker_color=PRIMARY_COLOR,
            opacity=0.82,
            name="Estudantes",
            hovertemplate="Faixa de nota: %{x}<br>Estudantes: %{y}<extra></extra>",
        )
    )
    fig.add_vline(
        x=mean_val,
        line_dash="dash",
        line_color=REFERENCE_COLOR,
        annotation_text=f"Média: {mean_val:.2f}",
        annotation_position="top right",
    )
    fig.add_vline(
        x=median_val,
        line_dash="dot",
        line_color="#0F766E",
        annotation_text=f"Mediana: {median_val:.2f}",
        annotation_position="top left",
    )
    fig.add_annotation(
        text=(
            f"<b>Estatísticas da NT_GER (n = {len(y):,})</b><br>"
            f"Média: {mean_val:.2f} · DP: {std_val:.2f}<br>"
            f"Mediana: {median_val:.2f} · IQR: {q25:.1f}–{q75:.1f}"
        ),
        x=0.99,
        y=0.96,
        xref="paper",
        yref="paper",
        xanchor="right",
        yanchor="top",
        align="left",
        showarrow=False,
        bgcolor="rgba(248, 250, 252, 0.92)",
        bordercolor="#CBD5E1",
        borderwidth=1,
        borderpad=8,
        font=dict(size=12, color="#0F172A"),
    )
    fig.update_layout(
        title=f"<b>{title}</b>",
        xaxis_title="Nota Geral (NT_GER)",
        yaxis_title="Quantidade de Estudantes",
        template=PLOTLY_TEMPLATE,
        height=430,
        margin=dict(t=70, l=60, r=30, b=55),
    )
    return fig


def _summarize_feature_for_bars(
    df: pd.DataFrame,
    column_name: str,
    target_column: str,
) -> pd.DataFrame:
    col = column_name.upper()
    subset = df[[col, target_column]].copy()

    if col == "NU_IDADE" and pd.api.types.is_numeric_dtype(subset[col]):
        bins = [0, 21, 23, 25, 29, 34, 120]
        labels = [
            "Até 21 anos",
            "22 a 23 anos",
            "24 a 25 anos",
            "26 a 29 anos",
            "30 a 34 anos",
            "35 anos ou mais",
        ]
        subset["label"] = (
            pd.cut(subset[col], bins=bins, labels=labels).astype(str).replace("nan", "Ausente / SI")
        )
        summary = (
            subset.groupby("label", as_index=False)
            .agg(
                count=(target_column, "size"),
                mean_score=(target_column, "mean"),
                std_score=(target_column, "std"),
                median_score=(target_column, "median"),
            )
        )
        order_map = {lbl: idx for idx, lbl in enumerate(labels + ["Ausente / SI"])}
        summary["_rank"] = summary["label"].map(lambda x: order_map.get(x, 999))
        summary = summary.sort_values("_rank").drop(columns="_rank")
    elif col == "ANO_IN_GRAD" and pd.api.types.is_numeric_dtype(subset[col]):
        bins = [0, 2010, 2011, 2012, 2013, 2014, 2020]
        labels = ["Até 2010", "2011", "2012", "2013", "2014", "2015 a 2017"]
        subset["label"] = (
            pd.cut(subset[col], bins=bins, labels=labels).astype(str).replace("nan", "Ausente / SI")
        )
        summary = (
            subset.groupby("label", as_index=False)
            .agg(
                count=(target_column, "size"),
                mean_score=(target_column, "mean"),
                std_score=(target_column, "std"),
                median_score=(target_column, "median"),
            )
        )
        order_map = {lbl: idx for idx, lbl in enumerate(labels + ["Ausente / SI"])}
        summary["_rank"] = summary["label"].map(lambda x: order_map.get(x, 999))
        summary = summary.sort_values("_rank").drop(columns="_rank")
    elif pd.api.types.is_numeric_dtype(subset[col]) and col not in CATEGORY_LABELS:
        binned = pd.qcut(subset[col], q=6, duplicates="drop")
        subset["label"] = binned.astype(str).replace("nan", "Ausente / SI")
        summary = (
            subset.groupby("label", as_index=False, sort=False)
            .agg(
                count=(target_column, "size"),
                mean_score=(target_column, "mean"),
                std_score=(target_column, "std"),
                median_score=(target_column, "median"),
            )
        )
    else:
        subset["_code"] = subset[col].map(
            lambda val: "Ausente" if pd.isna(val) else normalize_category_code(val)
        )
        summary = (
            subset.groupby("_code", as_index=False)
            .agg(
                count=(target_column, "size"),
                mean_score=(target_column, "mean"),
                std_score=(target_column, "std"),
                median_score=(target_column, "median"),
            )
        )
        known_order = list(CATEGORY_LABELS.get(col, {}).keys())
        if known_order:
            order_rank = {code: idx for idx, code in enumerate(known_order)}
            summary["_rank"] = summary["_code"].map(
                lambda code: order_rank.get(code, len(known_order) + (1 if code == "Ausente" else 0))
            )
            summary = summary.sort_values("_rank").drop(columns="_rank")
        else:
            summary = summary.sort_values("count", ascending=False)

        summary["label"] = summary["_code"].map(
            lambda code: "Ausente / SI" if code == "Ausente" else format_category_label(col, code)
        )

    summary["std_score"] = summary["std_score"].fillna(0.0)
    summary["pct"] = 100.0 * summary["count"] / len(subset)
    return summary.reset_index(drop=True)


def _build_feature_traces(summary: pd.DataFrame) -> tuple[go.Bar, go.Bar, go.Scatter]:
    y_positions = list(range(len(summary)))
    labels = summary["label"].tolist()
    counts = [int(c) for c in summary["count"]]
    pcts = summary["pct"].tolist()
    means = summary["mean_score"].tolist()
    stds = summary["std_score"].tolist()
    medians = summary["median_score"].tolist()

    bar_pct = go.Bar(
        y=y_positions,
        x=pcts,
        orientation="h",
        marker_color=PRIMARY_COLOR,
        text=[f"{pct:.1f}% ({cnt})" for pct, cnt in zip(pcts, counts)],
        textposition="outside",
        cliponaxis=False,
        customdata=list(zip(labels, counts)),
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            "Estudantes: %{customdata[1]}<br>"
            "Proporção: %{x:.1f}%<extra></extra>"
        ),
    )
    bar_score = go.Bar(
        y=y_positions,
        x=means,
        orientation="h",
        marker_color=ACCENT_COLOR,
        error_x=dict(
            type="data",
            array=stds,
            visible=True,
            color="rgba(15, 23, 42, 0.55)",
            thickness=1.5,
            width=3,
        ),
        customdata=list(zip(labels, stds, medians, counts)),
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            "Média NT_GER: %{x:.2f}<br>"
            "Desvio Padrão (DP): ±%{customdata[1]:.2f}<br>"
            "Mediana: %{customdata[2]:.2f}<br>"
            "Estudantes: %{customdata[3]}<extra></extra>"
        ),
    )
    score_labels = go.Scatter(
        y=y_positions,
        x=[m + s + 1.4 for m, s in zip(means, stds)],
        mode="text",
        text=[f"{m:.1f} (±{s:.1f})" for m, s in zip(means, stds)],
        textposition="middle right",
        textfont=dict(size=11, color="#0F172A"),
        cliponaxis=False,
        hoverinfo="skip",
    )
    return bar_pct, bar_score, score_labels


def plot_feature_carousel(
    df: pd.DataFrame,
    columns: Sequence[str],
    target_column: str = "NT_GER",
) -> go.Figure:
    """Create a pure-Plotly carousel with Prev/Next buttons, ±1 std error bars, and active card footer."""
    valid_columns = [c.upper() for c in columns if c.upper() in df.columns]
    if not valid_columns:
        raise ValueError("No requested columns were found in the DataFrame.")

    overall_mean = float(df[target_column].mean())
    overall_std = float(df[target_column].std())
    total_cards = len(valid_columns)
    summaries = [_summarize_feature_for_bars(df, col, target_column) for col in valid_columns]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Distribuição das Respostas (%)", f"Média da {target_column} (±1 DP) por Resposta"),
        shared_yaxes=True,
        horizontal_spacing=0.07,
    )

    first_pct_bar, first_score_bar, first_score_text = _build_feature_traces(summaries[0])
    fig.add_trace(first_pct_bar, row=1, col=1)
    fig.add_trace(first_score_bar, row=1, col=2)
    fig.add_trace(first_score_text, row=1, col=2)

    fig.add_vline(
        x=overall_mean,
        line_dash="dash",
        line_color=REFERENCE_COLOR,
        annotation_text=f"Média geral: {overall_mean:.1f} (±{overall_std:.1f})",
        annotation_position="top right",
        row=1,
        col=2,
    )

    base_annotations = [ann.to_plotly_json() for ann in fig.layout.annotations]
    animate_opts = {
        "mode": "immediate",
        "fromcurrent": False,
        "frame": {"duration": 0, "redraw": True},
        "transition": {"duration": 1},
    }

    def build_card_annotations(idx: int) -> list[dict[str, object]]:
        col = valid_columns[idx]
        short_label = get_short_feature_label(col)
        footer_text = f"<b>{short_label}</b>  ·  Card {idx + 1} de {total_cards} ({col})"
        return [
            *base_annotations,
            {
                "text": footer_text,
                "x": 0.5,
                "y": -0.25,
                "xref": "paper",
                "yref": "paper",
                "xanchor": "center",
                "yanchor": "middle",
                "showarrow": False,
                "bgcolor": "#F8FAFC",
                "bordercolor": "#CBD5E1",
                "borderwidth": 1,
                "borderpad": 8,
                "font": {"size": 13, "color": "#0F172A"},
            },
        ]

    def build_card_nav_buttons(idx: int) -> list[dict[str, object]]:
        prev_idx = (idx - 1) % total_cards
        next_idx = (idx + 1) % total_cards
        button_style = {
            "type": "buttons",
            "active": -1,
            "showactive": False,
            "y": -0.25,
            "yanchor": "middle",
            "bgcolor": "#F1F5F9",
            "bordercolor": "#94A3B8",
            "borderwidth": 1,
            "font": {"size": 13, "color": "#0F172A"},
        }
        return [
            {
                **button_style,
                "x": 0.0,
                "xanchor": "left",
                "buttons": [
                    {
                        "label": "  ◀ Anterior  ",
                        "method": "animate",
                        "args": [[str(prev_idx)], animate_opts],
                    }
                ],
            },
            {
                **button_style,
                "x": 1.0,
                "xanchor": "right",
                "buttons": [
                    {
                        "label": "  Próxima ▶  ",
                        "method": "animate",
                        "args": [[str(next_idx)], animate_opts],
                    }
                ],
            },
        ]

    frames: list[go.Frame] = []
    axis_meta: list[tuple[float, float, list[int], list[str], list[float]]] = []

    for idx, (col, summary) in enumerate(zip(valid_columns, summaries)):
        n_cats = len(summary)
        y_vals = list(range(n_cats))
        labels_order = summary["label"].tolist()
        y_range = [n_cats - 0.5, -0.5]

        x1_max = min(118.0, max(20.0, float(summary["pct"].max()) * 1.32))
        max_bar_end = float((summary["mean_score"] + summary["std_score"]).max())
        x2_max = min(108.0, max(82.0, max_bar_end + 26.0))
        axis_meta.append((x1_max, x2_max, y_vals, labels_order, y_range))

        bar_pct, bar_score, score_text = _build_feature_traces(summary)

        frames.append(
            go.Frame(
                name=str(idx),
                traces=[0, 1, 2],
                data=[bar_pct, bar_score, score_text],
                layout=go.Layout(
                    title=dict(text=format_plotly_title(col), y=0.96, yanchor="top"),
                    xaxis=dict(range=[0, x1_max]),
                    xaxis2=dict(range=[0, x2_max]),
                    yaxis=dict(
                        type="linear",
                        tickmode="array",
                        tickvals=y_vals,
                        ticktext=labels_order,
                        range=y_range,
                        autorange=False,
                    ),
                    yaxis2=dict(
                        type="linear",
                        range=y_range,
                        autorange=False,
                        showticklabels=False,
                        matches="y",
                    ),
                    annotations=build_card_annotations(idx),
                    updatemenus=build_card_nav_buttons(idx),
                ),
            )
        )

    fig.frames = frames
    first_x1, first_x2, first_y_vals, first_labels, first_y_range = axis_meta[0]

    fig.update_yaxes(
        type="linear",
        tickmode="array",
        tickvals=first_y_vals,
        ticktext=first_labels,
        range=first_y_range,
        autorange=False,
        row=1,
        col=1,
    )
    fig.update_yaxes(
        type="linear",
        range=first_y_range,
        autorange=False,
        showticklabels=False,
        matches="y",
        row=1,
        col=2,
    )
    fig.update_xaxes(title_text="% de Estudantes", range=[0, first_x1], row=1, col=1)
    fig.update_xaxes(title_text="Média NT_GER ± 1 DP (0–100)", range=[0, first_x2], row=1, col=2)

    fig.update_layout(
        title=dict(text=format_plotly_title(valid_columns[0]), y=0.96, yanchor="top"),
        annotations=build_card_annotations(0),
        updatemenus=build_card_nav_buttons(0),
        template=PLOTLY_TEMPLATE,
        showlegend=False,
        height=550,
        margin=dict(t=105, l=245, r=55, b=125),
    )
    return fig


def plot_model_comparison(
    y_true: pd.Series | np.ndarray,
    evaluations: Mapping[str, ModelEvaluation],
    default_model: str | None = None,
    split_label: str = "Validação",
) -> go.Figure:
    """Create a pure-Plotly interactive comparison (buttons/dropdown) of Actual vs. Predicted and Residuals."""
    model_names = list(evaluations.keys())
    if not model_names:
        raise ValueError("At least one model evaluation is required.")

    initial_name = default_model if default_model in evaluations else model_names[-1]
    initial_idx = model_names.index(initial_name)
    y_actual = np.round(np.asarray(y_true, dtype=float), 2)

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            f"Nota Real vs. Nota Prevista ({split_label})",
            "Distribuição dos Erros (Real − Previsto)",
        ),
        horizontal_spacing=0.11,
    )

    fig.add_trace(
        go.Scatter(
            x=[0, 100],
            y=[0, 100],
            mode="lines",
            line=dict(color=REFERENCE_COLOR, dash="dash", width=2),
            name="Previsão Perfeita",
            hoverinfo="skip",
            visible=True,
        ),
        row=1,
        col=1,
    )

    per_model_meta: list[dict[str, object]] = []
    for idx, model_name in enumerate(model_names):
        evaluation = evaluations[model_name]
        y_pred = np.round(np.asarray(evaluation.y_pred, dtype=float), 2)
        residuals = np.round(y_actual - y_pred, 2)
        is_visible = idx == initial_idx

        fig.add_trace(
            go.Scatter(
                x=y_actual.tolist(),
                y=y_pred.tolist(),
                mode="markers",
                marker=dict(color=PRIMARY_COLOR, size=6, opacity=0.40),
                name=model_name,
                hovertemplate="Real: %{x:.1f}<br>Previsto: %{y:.1f}<extra></extra>",
                visible=is_visible,
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Histogram(
                x=residuals.tolist(),
                nbinsx=35,
                marker_color=ACCENT_COLOR,
                opacity=0.80,
                name=f"Resíduos — {model_name}",
                hovertemplate="Erro: %{x:.1f} pts<br>Frequência: %{y}<extra></extra>",
                visible=is_visible,
            ),
            row=1,
            col=2,
        )

        metrics = evaluation.metrics
        title_text = (
            f"<b>{model_name}</b> | "
            f"MAE = {metrics['MAE']:.2f} · RMSE = {metrics['RMSE']:.2f} · R² = {metrics['R²']:.4f}"
        )
        residual_note = f"Média: {residuals.mean():.2f} | DP: {residuals.std():.2f}"
        per_model_meta.append(
            {
                "name": model_name,
                "title": title_text,
                "residual_note": residual_note,
            }
        )

    fig.add_vline(x=0, line_dash="dash", line_color="#0F172A", row=1, col=2)

    base_annotations = [ann.to_plotly_json() for ann in fig.layout.annotations]

    def build_annotations(note_text: str) -> list[dict[str, object]]:
        return [
            *base_annotations,
            {
                "text": note_text,
                "x": 0.98,
                "y": 0.98,
                "xref": "x2 domain",
                "yref": "y2 domain",
                "xanchor": "right",
                "yanchor": "top",
                "showarrow": False,
                "bgcolor": "rgba(255,255,255,0.85)",
                "bordercolor": "#CBD5E1",
                "borderwidth": 1,
                "borderpad": 4,
                "font": {"size": 12, "color": "#0F172A"},
            },
        ]

    total_traces = 1 + 2 * len(model_names)
    menu_buttons = []
    for idx, meta in enumerate(per_model_meta):
        visibility = [True] + [False] * (total_traces - 1)
        visibility[1 + 2 * idx] = True
        visibility[2 + 2 * idx] = True
        menu_buttons.append(
            {
                "label": meta["name"],
                "method": "update",
                "args": [
                    {"visible": visibility},
                    {
                        "title.text": meta["title"],
                        "annotations": build_annotations(str(meta["residual_note"])),
                    },
                ],
            }
        )

    menu_type = "buttons" if len(model_names) <= 4 else "dropdown"
    initial_meta = per_model_meta[initial_idx]

    fig.update_xaxes(title_text="Nota Real (NT_GER)", range=[0, 100], row=1, col=1)
    fig.update_yaxes(title_text="Nota Prevista", range=[0, 100], row=1, col=1)
    fig.update_xaxes(title_text="Erro em pontos (Real − Previsto)", row=1, col=2)
    fig.update_yaxes(title_text="Frequência", row=1, col=2)

    updatemenus_cfg = (
        [
            {
                "type": menu_type,
                "direction": "right" if menu_type == "buttons" else "down",
                "active": initial_idx,
                "x": 0.0,
                "xanchor": "left",
                "y": 1.19,
                "yanchor": "top",
                "pad": {"r": 8, "t": 4},
                "bgcolor": "#F8FAFC",
                "bordercolor": "#CBD5E1",
                "buttons": menu_buttons,
            }
        ]
        if len(model_names) > 1
        else []
    )

    fig.update_layout(
        title=dict(text=initial_meta["title"], y=0.97, yanchor="top"),
        annotations=build_annotations(str(initial_meta["residual_note"])),
        template=PLOTLY_TEMPLATE,
        showlegend=False,
        height=470 if len(model_names) == 1 else 500,
        margin=dict(t=95 if len(model_names) == 1 else 130, l=60, r=30, b=55),
        updatemenus=updatemenus_cfg,
    )
    return fig


def plot_feature_importance(
    importance_df: pd.DataFrame,
    title: str = "Top 10 Variáveis Mais Relevantes (Random Forest — CC 2017)",
) -> go.Figure:
    """Plot a horizontal Plotly bar chart of top feature importances."""
    ordered = importance_df.sort_values(by="Importancia", ascending=True)

    fig = go.Figure(
        go.Bar(
            x=ordered["Importancia"],
            y=ordered["Variavel"],
            orientation="h",
            marker_color=PRIMARY_COLOR,
            text=ordered["Importancia"].map(lambda v: f"{100.0 * v:.1f}%"),
            textposition="outside",
            cliponaxis=False,
            customdata=ordered["Variavel_Codigo"],
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Código: %{customdata}<br>"
                "Importância relativa: %{x:.4f}<extra></extra>"
            ),
        )
    )
    max_imp = float(ordered["Importancia"].max()) if len(ordered) else 1.0
    fig.update_layout(
        title=f"<b>{title}</b>",
        xaxis_title="Importância Relativa (Redução de Impureza)",
        yaxis_title="",
        xaxis=dict(range=[0, max_imp * 1.18]),
        template=PLOTLY_TEMPLATE,
        height=440,
        margin=dict(t=70, l=290, r=50, b=55),
    )
    return fig


def plot_perception_correlations(
    df: pd.DataFrame,
    columns: Sequence[str],
    target_column: str = "NT_GER",
    top_positive: int = 8,
    top_negative: int = 6,
    title: str = "Correlação das Questões de Percepção (Q27–Q68) com NT_GER",
) -> go.Figure:
    """Plot a diverging horizontal Plotly bar chart of the strongest correlations with NT_GER."""
    valid_cols = [c.upper() for c in columns if c.upper() in df.columns]
    corrs = (
        df[valid_cols]
        .apply(pd.to_numeric, errors="coerce")
        .corrwith(df[target_column])
        .dropna()
        .sort_values()
    )

    neg_part = corrs.head(top_negative)
    pos_part = corrs.tail(top_positive)
    combined = pd.concat([neg_part, pos_part])
    combined = combined[~combined.index.duplicated(keep="last")].sort_values()

    labels = [get_short_feature_label(col) for col in combined.index]
    descriptions = [get_column_description(col) for col in combined.index]
    values = combined.values.tolist()
    colors = [PRIMARY_COLOR if v >= 0 else ACCENT_COLOR for v in values]

    fig = go.Figure(
        go.Bar(
            y=labels,
            x=values,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in values],
            textposition="outside",
            cliponaxis=False,
            customdata=list(zip(combined.index.tolist(), descriptions)),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "%{customdata[1]}<br>"
                "Correlação de Pearson (r): %{x:+.4f}<extra></extra>"
            ),
        )
    )
    fig.add_vline(x=0, line_color="#0F172A", line_width=1.2)

    min_x = min(-0.08, float(min(values)) * 1.35)
    max_x = max(0.18, float(max(values)) * 1.25)
    fig.update_layout(
        title=f"<b>{title}</b>",
        xaxis_title="Correlação de Pearson (r) com NT_GER",
        yaxis_title="",
        xaxis=dict(range=[min_x, max_x]),
        template=PLOTLY_TEMPLATE,
        height=max(440, 120 + 28 * len(combined)),
        margin=dict(t=70, l=250, r=50, b=55),
    )
    return fig


def plot_ablation_study(
    ablation_df: pd.DataFrame,
    title: str = "Teste Controlado A/B — Impacto da Expansão de Features na Validação",
) -> go.Figure:
    """Plot side-by-side R² and MAE progression across progressive feature sets for each model."""
    models = ablation_df["Modelo"].unique().tolist()
    palette = [PRIMARY_COLOR, ACCENT_COLOR, "#0F766E", "#7C3AED"]

    short_labels = [
        name.split("(")[0].strip() for name in ablation_df["Conjunto de Features"].unique().tolist()
    ]
    full_names = ablation_df["Conjunto de Features"].unique().tolist()
    label_map = dict(zip(full_names, short_labels))

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Evolução do R² (quanto maior, melhor)", "Evolução do MAE em pontos (quanto menor, melhor)"),
        horizontal_spacing=0.10,
    )

    for idx, model_name in enumerate(models):
        sub = ablation_df[ablation_df["Modelo"] == model_name]
        color = palette[idx % len(palette)]
        x_vals = [label_map[name] for name in sub["Conjunto de Features"]]

        fig.add_trace(
            go.Bar(
                name=model_name,
                x=x_vals,
                y=sub["R²"],
                marker_color=color,
                text=sub["R²"].map(lambda v: f"{v:.4f}"),
                textposition="outside",
                cliponaxis=False,
                customdata=list(zip(sub["Conjunto de Features"], sub["Δ R² vs. Base"], sub["Features Codificadas"])),
                hovertemplate=(
                    f"<b>{model_name}</b><br>"
                    "%{customdata[0]}<br>"
                    "R²: %{y:.4f} (Δ vs. base: %{customdata[1]:+.4f})<br>"
                    "Features codificadas: %{customdata[2]}<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Bar(
                name=model_name,
                x=x_vals,
                y=sub["MAE"],
                marker_color=color,
                text=sub["MAE"].map(lambda v: f"{v:.2f}"),
                textposition="outside",
                cliponaxis=False,
                showlegend=False,
                customdata=list(zip(sub["Conjunto de Features"], sub["RMSE"])),
                hovertemplate=(
                    f"<b>{model_name}</b><br>"
                    "%{customdata[0]}<br>"
                    "MAE: %{y:.2f} · RMSE: %{customdata[1]:.2f}<extra></extra>"
                ),
            ),
            row=1,
            col=2,
        )

    fig.update_yaxes(title_text="R² (Validação)", range=[0.24, float(ablation_df["R²"].max()) * 1.12], row=1, col=1)
    fig.update_yaxes(title_text="MAE (pontos)", range=[8.2, float(ablation_df["MAE"].max()) * 1.04], row=1, col=2)
    fig.update_xaxes(tickangle=-15)
    fig.update_layout(
        title=f"<b>{title}</b>",
        barmode="group",
        template=PLOTLY_TEMPLATE,
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="center", x=0.5),
        height=480,
        margin=dict(t=105, l=60, r=30, b=95),
    )
    return fig


def plot_feature_selection_comparison(
    comparison_df: pd.DataFrame,
    title: str = "Seleção de Variáveis (LassoCV L1) — Dimensionalidade vs. Desempenho",
) -> go.Figure:
    """Plot R² before vs. after L1 feature selection alongside active feature count."""
    scenarios = comparison_df["Cenário"].unique().tolist()
    colors = [PRIMARY_COLOR, "#0F766E"]

    fig = go.Figure()
    for idx, scenario in enumerate(scenarios):
        sub = comparison_df[comparison_df["Cenário"] == scenario]
        n_feats = int(sub["Features Ativas"].iloc[0])
        fig.add_trace(
            go.Bar(
                name=f"{scenario} ({n_feats} features)",
                x=sub["Modelo"],
                y=sub["R²"],
                marker_color=colors[idx % len(colors)],
                text=[
                    f"R² = {r2:.4f}<br>MAE = {mae:.2f}"
                    for r2, mae in zip(sub["R²"], sub["MAE"])
                ],
                textposition="outside",
                cliponaxis=False,
                customdata=list(zip(sub["MAE"], sub["RMSE"], sub["Features Ativas"])),
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    f"{scenario}<br>"
                    "Features ativas: %{customdata[2]}<br>"
                    "R²: %{y:.4f} · MAE: %{customdata[0]:.2f} · RMSE: %{customdata[1]:.2f}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title=f"<b>{title}</b>",
        yaxis_title="R² (Validação)",
        yaxis=dict(range=[0.28, float(comparison_df["R²"].max()) * 1.12]),
        barmode="group",
        template=PLOTLY_TEMPLATE,
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="center", x=0.5),
        height=430,
        margin=dict(t=95, l=60, r=30, b=55),
    )
    return fig


def plot_cv_model_comparison(
    cv_df: pd.DataFrame,
    title: str = "Validação Cruzada (5-Fold CV) vs. Validação — Comparação entre Famílias",
) -> go.Figure:
    """Plot 5-Fold CV R² (±1 std) alongside validation R² across model families."""
    ordered = cv_df.sort_values(by="Val R²", ascending=True).reset_index(drop=True)
    y_pos = list(range(len(ordered)))

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("R² Médio na Validação Cruzada (5-Fold ±1 DP)", "R² no Conjunto de Validação"),
        shared_yaxes=True,
        horizontal_spacing=0.08,
    )
    fig.add_trace(
        go.Bar(
            y=y_pos,
            x=ordered["CV R² Média"].tolist(),
            orientation="h",
            marker_color=PRIMARY_COLOR,
            error_x=dict(
                type="data",
                array=ordered["CV R² DP"].tolist(),
                visible=True,
                color="rgba(15, 23, 42, 0.55)",
                thickness=1.5,
                width=4,
            ),
            customdata=list(zip(ordered["Modelo"], ordered["CV R² DP"], ordered["CV MAE Média"])),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "CV R²: %{x:.4f} (±%{customdata[1]:.4f})<br>"
                "CV MAE: %{customdata[2]:.2f} pts<extra></extra>"
            ),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            y=y_pos,
            x=[m + s + 0.008 for m, s in zip(ordered["CV R² Média"], ordered["CV R² DP"])],
            mode="text",
            text=[f"{m:.4f} (±{s:.3f})" for m, s in zip(ordered["CV R² Média"], ordered["CV R² DP"])],
            textposition="middle right",
            textfont=dict(size=11, color="#0F172A"),
            cliponaxis=False,
            hoverinfo="skip",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            y=y_pos,
            x=ordered["Val R²"].tolist(),
            orientation="h",
            marker_color=ACCENT_COLOR,
            text=[f"{r2:.4f} (MAE {mae:.2f})" for r2, mae in zip(ordered["Val R²"], ordered["Val MAE"])],
            textposition="outside",
            cliponaxis=False,
            customdata=list(zip(ordered["Modelo"], ordered["Val MAE"], ordered["Val RMSE"])),
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Val R²: %{x:.4f}<br>"
                "Val MAE: %{customdata[1]:.2f} · Val RMSE: %{customdata[2]:.2f}<extra></extra>"
            ),
        ),
        row=1,
        col=2,
    )

    max_cv = float((ordered["CV R² Média"] + ordered["CV R² DP"]).max())
    max_val = float(ordered["Val R²"].max())

    fig.update_yaxes(
        type="linear",
        tickmode="array",
        tickvals=y_pos,
        ticktext=ordered["Modelo"].tolist(),
        range=[-0.5, len(ordered) - 0.5],
        row=1,
        col=1,
    )
    fig.update_yaxes(showticklabels=False, matches="y", row=1, col=2)
    fig.update_xaxes(title_text="CV R² (5-Fold)", range=[0.20, max_cv + 0.11], row=1, col=1)
    fig.update_xaxes(title_text="R² na Validação", range=[0.20, max_val + 0.13], row=1, col=2)

    fig.update_layout(
        title=f"<b>{title}</b>",
        template=PLOTLY_TEMPLATE,
        showlegend=False,
        height=max(420, 120 + 46 * len(ordered)),
        margin=dict(t=85, l=215, r=55, b=55),
    )
    return fig


def plot_tuning_before_after(
    tuning_df: pd.DataFrame,
    title: str = "Impacto do Ajuste de Hiperparâmetros (5-Fold CV) na Validação",
) -> go.Figure:
    """Plot validation R² before vs. after hyperparameter tuning for each tuned candidate."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Padrão (Inicial)",
            x=tuning_df["Família"],
            y=tuning_df["Val R² Inicial"],
            marker_color="#94A3B8",
            text=tuning_df["Val R² Inicial"].map(lambda v: f"{v:.4f}"),
            textposition="outside",
            cliponaxis=False,
            customdata=tuning_df["CV R² Inicial"],
            hovertemplate="<b>%{x} (Inicial)</b><br>Val R²: %{y:.4f}<br>CV R²: %{customdata:.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Otimizado (K-Fold)",
            x=tuning_df["Família"],
            y=tuning_df["Val R² Otimizado"],
            marker_color=PRIMARY_COLOR,
            text=[
                f"{r2:.4f}<br>({delta:+.4f})"
                for r2, delta in zip(tuning_df["Val R² Otimizado"], tuning_df["Δ Val R²"])
            ],
            textposition="outside",
            cliponaxis=False,
            customdata=list(zip(tuning_df["CV R² Otimizado"], tuning_df["Val MAE Otimizado"])),
            hovertemplate=(
                "<b>%{x} (Otimizado)</b><br>"
                "Val R²: %{y:.4f}<br>"
                "CV R²: %{customdata[0]:.4f} · Val MAE: %{customdata[1]:.2f}<extra></extra>"
            ),
        )
    )
    max_y = float(max(tuning_df["Val R² Inicial"].max(), tuning_df["Val R² Otimizado"].max()))
    fig.update_layout(
        title=f"<b>{title}</b>",
        yaxis_title="R² (Validação)",
        yaxis=dict(range=[0.28, max_y * 1.14]),
        barmode="group",
        template=PLOTLY_TEMPLATE,
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="center", x=0.5),
        height=440,
        margin=dict(t=95, l=60, r=30, b=55),
    )
    return fig


def plot_overfitting_analysis(
    comparison_df: pd.DataFrame,
    title: str = "Análise de Overfitting — Treino vs. Validação (R² e Gap de Generalização)",
) -> go.Figure:
    """Plot Train vs. Validation R² alongside generalization gap (Train - Val) for each model."""
    ordered = comparison_df.sort_values(by="Val R²", ascending=False).reset_index(drop=True)
    gap = ordered["Train R²"] - ordered["Val R²"]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("R²: Treino vs. Validação", "Gap de Overfitting (Treino − Validação)"),
        horizontal_spacing=0.10,
    )
    fig.add_trace(
        go.Bar(
            name="Treino",
            x=ordered["Modelo"],
            y=ordered["Train R²"],
            marker_color="#94A3B8",
            text=ordered["Train R²"].map(lambda v: f"{v:.3f}"),
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{x}</b><br>Treino R²: %{y:.4f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            name="Validação",
            x=ordered["Modelo"],
            y=ordered["Val R²"],
            marker_color=PRIMARY_COLOR,
            text=ordered["Val R²"].map(lambda v: f"{v:.3f}"),
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{x}</b><br>Validação R²: %{y:.4f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    gap_colors = [REFERENCE_COLOR if g > 0.25 else (ACCENT_COLOR if g > 0.15 else "#0F766E") for g in gap]
    fig.add_trace(
        go.Bar(
            name="Gap (Treino − Val)",
            x=ordered["Modelo"],
            y=gap,
            marker_color=gap_colors,
            text=gap.map(lambda v: f"+{v:.3f}"),
            textposition="outside",
            cliponaxis=False,
            showlegend=False,
            hovertemplate="<b>%{x}</b><br>Gap R² (Treino − Val): %{y:.4f}<extra></extra>",
        ),
        row=1,
        col=2,
    )

    fig.update_yaxes(title_text="R²", range=[0, min(1.0, float(ordered["Train R²"].max()) * 1.16)], row=1, col=1)
    fig.update_yaxes(title_text="Δ R² (Treino − Validação)", range=[0, float(gap.max()) * 1.22], row=1, col=2)
    fig.update_xaxes(tickangle=-18)
    fig.update_layout(
        title=f"<b>{title}</b>",
        barmode="group",
        template=PLOTLY_TEMPLATE,
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="center", x=0.23),
        height=470,
        margin=dict(t=105, l=60, r=30, b=95),
    )
    return fig


def plot_stacking_weights(
    weights: Mapping[str, float],
    title: str = "Pesos do Meta-Modelo (RidgeCV) no Stacking Ensemble",
) -> go.Figure:
    """Plot the learned meta-learner weights for each base family in the Stacking ensemble."""
    items = sorted(weights.items(), key=lambda kv: kv[1])
    names = [k for k, _ in items]
    vals = [v for _, v in items]
    colors = [PRIMARY_COLOR if v >= 0 else ACCENT_COLOR for v in vals]

    fig = go.Figure(
        go.Bar(
            y=names,
            x=vals,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in vals],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Peso no Stacking: %{x:+.4f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_color="#0F172A", line_width=1.2)
    min_x = min(-0.08, float(min(vals)) * 1.35)
    max_x = max(0.45, float(max(vals)) * 1.25)
    fig.update_layout(
        title=f"<b>{title}</b>",
        xaxis_title="Coeficiente no Meta-Modelo (RidgeCV)",
        yaxis_title="",
        xaxis=dict(range=[min_x, max_x]),
        template=PLOTLY_TEMPLATE,
        height=360,
        margin=dict(t=70, l=215, r=50, b=50),
    )
    return fig


def plot_multi_edition_comparison(
    multi_df: pd.DataFrame,
    title: str = "Efeito de Múltiplas Edições (2011, 2014, 2017) no Teste 2017",
) -> go.Figure:
    """Plot R² and MAE on the fixed 2017 CS test set across single-, multi-edition, and out-of-time runs."""
    labels = multi_df["Cenário de Treino (Avaliado no Teste 2017)"].tolist()
    r2_vals = multi_df["Teste 2017 R²"].tolist()
    mae_vals = multi_df["Teste 2017 MAE"].tolist()
    n_train = multi_df["Registros de Treino"].tolist()
    deltas = multi_df["Δ R² vs. Só 2017"].tolist()

    bar_colors = ["#64748B", PRIMARY_COLOR, "#0F766E", ACCENT_COLOR][: len(labels)]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("R² no Teste 2017 (quanto maior, melhor)", "MAE no Teste 2017 (quanto menor, melhor)"),
        horizontal_spacing=0.11,
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=r2_vals,
            marker_color=bar_colors,
            text=[f"{r2:.4f}<br>({d:+.4f})" for r2, d in zip(r2_vals, deltas)],
            textposition="outside",
            cliponaxis=False,
            customdata=n_train,
            hovertemplate="<b>%{x}</b><br>Treino: %{customdata:,} alunos<br>Teste 2017 R²: %{y:.4f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=mae_vals,
            marker_color=bar_colors,
            text=[f"{m:.2f} pts" for m in mae_vals],
            textposition="outside",
            cliponaxis=False,
            customdata=multi_df["Teste 2017 RMSE"].tolist(),
            hovertemplate="<b>%{x}</b><br>MAE: %{y:.2f} pts · RMSE: %{customdata:.2f} pts<extra></extra>",
        ),
        row=1,
        col=2,
    )
    fig.update_yaxes(title_text="R² (Teste 2017)", range=[0.20, max(r2_vals) * 1.18], row=1, col=1)
    fig.update_yaxes(title_text="MAE (pontos)", range=[7.5, max(mae_vals) * 1.10], row=1, col=2)
    fig.update_xaxes(tickangle=-15)
    fig.update_layout(
        title=f"<b>{title}</b>",
        template=PLOTLY_TEMPLATE,
        showlegend=False,
        height=470,
        margin=dict(t=90, l=60, r=30, b=105),
    )
    return fig


def plot_cross_area_comparison(
    cross_df: pd.DataFrame,
    title: str = "Replicação em 5 Cursos de Áreas Distintas (Teste)",
) -> go.Figure:
    """Compare Ridge vs. LightGBM test R² and LightGBM RMSE vs. target std across distinct areas."""
    courses = cross_df["Curso (Edição)"].tolist()

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("R² no Teste: Ridge vs. LightGBM", "Dispersão Original (DP) vs. Erro do Modelo (RMSE)"),
        horizontal_spacing=0.11,
    )
    fig.add_trace(
        go.Bar(
            name="Ridge (Otimizado)",
            x=courses,
            y=cross_df["Ridge R² (Teste)"],
            marker_color="#94A3B8",
            text=cross_df["Ridge R² (Teste)"].map(lambda v: f"{v:.3f}"),
            textposition="outside",
            cliponaxis=False,
            customdata=cross_df["Área"],
            hovertemplate="<b>%{x}</b> (%{customdata})<br>Ridge R²: %{y:.4f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            name="LightGBM (Cat. Nativas)",
            x=courses,
            y=cross_df["LightGBM R² (Teste)"],
            marker_color=PRIMARY_COLOR,
            text=cross_df["LightGBM R² (Teste)"].map(lambda v: f"{v:.3f}"),
            textposition="outside",
            cliponaxis=False,
            customdata=list(zip(cross_df["Área"], cross_df["Estudantes"], cross_df["LightGBM MAE"])),
            hovertemplate=(
                "<b>%{x}</b> (%{customdata[0]})<br>"
                "Estudantes: %{customdata[1]:,}<br>"
                "LightGBM R²: %{y:.4f} · MAE: %{customdata[2]:.2f}<extra></extra>"
            ),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            name="DP Original da NT_GER",
            x=courses,
            y=cross_df["DP NT_GER"],
            marker_color="#CBD5E1",
            text=cross_df["DP NT_GER"].map(lambda v: f"{v:.1f}"),
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{x}</b><br>DP Original NT_GER: %{y:.2f} pts<extra></extra>",
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(
            name="RMSE LightGBM (Teste)",
            x=courses,
            y=cross_df["LightGBM RMSE"],
            marker_color=ACCENT_COLOR,
            text=cross_df["LightGBM RMSE"].map(lambda v: f"{v:.1f}"),
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{x}</b><br>RMSE LightGBM: %{y:.2f} pts<extra></extra>",
        ),
        row=1,
        col=2,
    )

    max_r2 = float(max(cross_df["Ridge R² (Teste)"].max(), cross_df["LightGBM R² (Teste)"].max()))
    max_std = float(cross_df["DP NT_GER"].max())
    fig.update_yaxes(title_text="R² (Teste)", range=[0, max_r2 * 1.18], row=1, col=1)
    fig.update_yaxes(title_text="Pontos na NT_GER", range=[0, max_std * 1.18], row=1, col=2)
    fig.update_xaxes(tickangle=-18)
    fig.update_layout(
        title=f"<b>{title}</b>",
        barmode="group",
        template=PLOTLY_TEMPLATE,
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="center", x=0.5),
        height=500,
        margin=dict(t=110, l=60, r=30, b=105),
    )
    return fig


def plot_multi_dataset_predictions(
    predictions_by_dataset: Mapping[str, Mapping[str, object]],
    default_dataset: str | None = None,
    title_prefix: str = "Predições no Teste (LightGBM Cat. Nativas)",
) -> go.Figure:
    """Interactive Buttons Plotly chart comparing Actual vs. Predicted and Residuals across datasets."""
    dataset_names = list(predictions_by_dataset.keys())
    if not dataset_names:
        raise ValueError("At least one dataset prediction bundle is required.")

    initial_name = default_dataset if default_dataset in predictions_by_dataset else dataset_names[0]
    initial_idx = dataset_names.index(initial_name)

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Nota Real vs. Nota Prevista (Teste)",
            "Distribuição dos Erros (Real − Previsto)",
        ),
        horizontal_spacing=0.11,
    )

    fig.add_trace(
        go.Scatter(
            x=[0, 100],
            y=[0, 100],
            mode="lines",
            line=dict(color=REFERENCE_COLOR, dash="dash", width=2),
            name="Previsão Perfeita",
            hoverinfo="skip",
            visible=True,
        ),
        row=1,
        col=1,
    )

    meta_list: list[dict[str, object]] = []
    for idx, ds_name in enumerate(dataset_names):
        bundle = predictions_by_dataset[ds_name]
        y_true = np.round(np.asarray(bundle["y_true"], dtype=float), 2)
        y_pred = np.round(np.asarray(bundle["y_pred"], dtype=float), 2)
        residuals = np.round(y_true - y_pred, 2)
        metrics: Mapping[str, float] = bundle["metrics"]  # type: ignore[assignment]
        res_mean = float(bundle.get("residuals_mean", residuals.mean()))  # type: ignore[arg-type]
        res_std = float(bundle.get("residuals_std", residuals.std()))  # type: ignore[arg-type]
        n_test = int(bundle.get("n_test", len(y_true)))  # type: ignore[arg-type]
        is_vis = idx == initial_idx

        fig.add_trace(
            go.Scatter(
                x=y_true.tolist(),
                y=y_pred.tolist(),
                mode="markers",
                marker=dict(color=PRIMARY_COLOR, size=5, opacity=0.36),
                name=ds_name,
                hovertemplate="Real: %{x:.1f}<br>Previsto: %{y:.1f}<extra></extra>",
                visible=is_vis,
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Histogram(
                x=residuals.tolist(),
                nbinsx=35,
                marker_color=ACCENT_COLOR,
                opacity=0.80,
                name=f"Resíduos — {ds_name}",
                hovertemplate="Erro: %{x:.1f} pts<br>Frequência: %{y}<extra></extra>",
                visible=is_vis,
            ),
            row=1,
            col=2,
        )

        title_text = (
            f"<b>{title_prefix} — {ds_name}</b> (n={n_test:,})<br>"
            f"<sup>MAE = {metrics['MAE']:.2f} · RMSE = {metrics['RMSE']:.2f} · R² = {metrics['R²']:.4f}</sup>"
        )
        note_text = f"Média: {res_mean:.2f} | DP: {res_std:.2f}"
        meta_list.append({"name": ds_name, "title": title_text, "note": note_text})

    fig.add_vline(x=0, line_dash="dash", line_color="#0F172A", row=1, col=2)
    base_annotations = [ann.to_plotly_json() for ann in fig.layout.annotations]

    def build_annotations(note_text: str) -> list[dict[str, object]]:
        return [
            *base_annotations,
            {
                "text": note_text,
                "x": 0.98,
                "y": 0.98,
                "xref": "x2 domain",
                "yref": "y2 domain",
                "xanchor": "right",
                "yanchor": "top",
                "showarrow": False,
                "bgcolor": "rgba(255,255,255,0.85)",
                "bordercolor": "#CBD5E1",
                "borderwidth": 1,
                "borderpad": 4,
                "font": {"size": 12, "color": "#0F172A"},
            },
        ]

    total_traces = 1 + 2 * len(dataset_names)
    buttons = []
    for idx, meta in enumerate(meta_list):
        vis = [True] + [False] * (total_traces - 1)
        vis[1 + 2 * idx] = True
        vis[2 + 2 * idx] = True
        buttons.append(
            {
                "label": meta["name"],
                "method": "update",
                "args": [
                    {"visible": vis},
                    {
                        "title.text": meta["title"],
                        "annotations": build_annotations(str(meta["note"])),
                    },
                ],
            }
        )

    initial_meta = meta_list[initial_idx]
    fig.update_xaxes(title_text="Nota Real (NT_GER)", range=[0, 100], row=1, col=1)
    fig.update_yaxes(title_text="Nota Prevista", range=[0, 100], row=1, col=1)
    fig.update_xaxes(title_text="Erro em pontos (Real − Previsto)", row=1, col=2)
    fig.update_yaxes(title_text="Frequência", row=1, col=2)

    fig.update_layout(
        title=dict(text=initial_meta["title"], y=0.96, yanchor="top"),
        annotations=build_annotations(str(initial_meta["note"])),
        updatemenus=[
            {
                "type": "buttons",
                "direction": "right",
                "active": initial_idx,
                "x": 0.0,
                "xanchor": "left",
                "y": 1.19,
                "yanchor": "top",
                "bgcolor": "#F8FAFC",
                "bordercolor": "#CBD5E1",
                "font": {"size": 11},
                "buttons": buttons,
            }
        ],
        template=PLOTLY_TEMPLATE,
        showlegend=False,
        height=510,
        margin=dict(t=140, l=60, r=30, b=55),
    )
    return fig


def plot_course_editions_trends(
    history_df: pd.DataFrame,
    title: str = "Evolução da Média da NT_GER ao Longo das Edições (2009–2019)",
) -> go.Figure:
    """Interactive Plotly line chart of mean NT_GER across editions (all courses + per-course ±1 std)."""
    courses = history_df["Curso"].unique().tolist()
    palette = ["#2563EB", "#F97316", "#0F766E", "#7C3AED", "#DC2626"]
    course_colors = {c: palette[i % len(palette)] for i, c in enumerate(courses)}

    fig = go.Figure()

    # Traces 0 .. len(courses)-1: overview multi-line comparison (all courses together)
    for course_name in courses:
        sub = history_df[history_df["Curso"] == course_name].sort_values("Edição")
        color = course_colors[course_name]
        fig.add_trace(
            go.Scatter(
                x=sub["Edição"].tolist(),
                y=sub["Média NT_GER"].tolist(),
                mode="lines+markers+text",
                name=course_name,
                line=dict(color=color, width=3),
                marker=dict(size=9),
                text=[f"{v:.1f}" for v in sub["Média NT_GER"]],
                textposition="top center",
                textfont=dict(size=11, color=color),
                customdata=list(
                    zip(
                        sub["Área"].tolist(),
                        sub["DP NT_GER"].tolist(),
                        sub["Mediana NT_GER"].tolist(),
                        sub["Estudantes"].tolist(),
                    )
                ),
                hovertemplate=(
                    f"<b>{course_name}</b> (%{{customdata[0]}})<br>"
                    "Edição: %{x}<br>"
                    "Média NT_GER: %{y:.2f} (±%{customdata[1]:.2f})<br>"
                    "Mediana: %{customdata[2]:.2f}<br>"
                    "Estudantes válidos: %{customdata[3]:,}<extra></extra>"
                ),
                visible=True,
            )
        )

    # Per-course detailed view: ±1 DP band (upper + lower fill), Mean line, Median dashed line (4 traces/course)
    for course_name in courses:
        sub = history_df[history_df["Curso"] == course_name].sort_values("Edição")
        color = course_colors[course_name]
        years = sub["Edição"].tolist()
        means = sub["Média NT_GER"].to_numpy(dtype=float)
        stds = sub["DP NT_GER"].to_numpy(dtype=float)
        medians = sub["Mediana NT_GER"].tolist()
        upper = np.clip(means + stds, 0, 100).tolist()
        lower = np.clip(means - stds, 0, 100).tolist()

        fig.add_trace(
            go.Scatter(
                x=years,
                y=upper,
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
                visible=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=years,
                y=lower,
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(37, 99, 235, 0.13)",
                name="Faixa ±1 DP",
                hoverinfo="skip",
                visible=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=years,
                y=means.tolist(),
                mode="lines+markers+text",
                name="Média NT_GER",
                line=dict(color=color, width=3.2),
                marker=dict(size=10),
                text=[f"{m:.1f} (±{s:.1f})" for m, s in zip(means, stds)],
                textposition="top center",
                textfont=dict(size=11, color="#0F172A"),
                customdata=list(zip(stds.tolist(), medians, sub["Estudantes"].tolist())),
                hovertemplate=(
                    f"<b>{course_name}</b> — Edição %{{x}}<br>"
                    "Média NT_GER: %{y:.2f} (±%{customdata[0]:.2f})<br>"
                    "Mediana: %{customdata[1]:.2f}<br>"
                    "Estudantes: %{customdata[2]:,}<extra></extra>"
                ),
                visible=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=years,
                y=medians,
                mode="lines+markers",
                name="Mediana NT_GER",
                line=dict(color="#0F766E", width=2, dash="dot"),
                marker=dict(size=7),
                hovertemplate=f"<b>{course_name}</b> — Edição %{{x}}<br>Mediana: %{{y:.2f}}<extra></extra>",
                visible=False,
            )
        )

    n_courses = len(courses)
    total_traces = n_courses + 4 * n_courses

    buttons = [
        {
            "label": "Todos os Cursos",
            "method": "update",
            "args": [
                {"visible": [i < n_courses for i in range(total_traces)]},
                {
                    "title.text": f"<b>{title}</b> — Comparativo Geral",
                    "yaxis.range": [25, 72],
                    "showlegend": True,
                },
            ],
        }
    ]
    for idx, course_name in enumerate(courses):
        vis = [False] * total_traces
        start = n_courses + 4 * idx
        for offset in range(4):
            vis[start + offset] = True
        buttons.append(
            {
                "label": course_name,
                "method": "update",
                "args": [
                    {"visible": vis},
                    {
                        "title.text": f"<b>{title}</b> — {course_name} (Média ± 1 DP e Mediana)",
                        "yaxis.range": [15, 85],
                        "showlegend": True,
                    },
                ],
            }
        )

    fig.update_layout(
        title=dict(text=f"<b>{title}</b> — Comparativo Geral", y=0.96, yanchor="top"),
        xaxis=dict(title="Edição do ENADE", dtick=1, range=[2008.5, 2019.5]),
        yaxis=dict(title="Nota Geral (NT_GER)", range=[25, 72]),
        updatemenus=[
            {
                "type": "buttons",
                "direction": "right",
                "active": 0,
                "x": 0.0,
                "xanchor": "left",
                "y": 1.19,
                "yanchor": "top",
                "bgcolor": "#F8FAFC",
                "bordercolor": "#CBD5E1",
                "font": {"size": 11},
                "buttons": buttons,
            }
        ],
        legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5),
        template=PLOTLY_TEMPLATE,
        height=520,
        margin=dict(t=135, l=65, r=35, b=95),
    )
    return fig


def plot_classification_diagnostics(
    classification_bundle: Mapping[str, object],
    title: str = "Classificação Binária — Bom vs. Ruim (CC 2017)",
) -> go.Figure:
    """Interactive Buttons Plotly chart showing ROC Curves and Confusion Matrix per threshold scenario."""
    details: Mapping[str, Mapping[str, object]] = classification_bundle["details_by_scenario"]  # type: ignore[assignment]
    scenarios = list(details.keys())

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Curva ROC (Regressão Logística vs. LightGBM)", "Matriz de Confusão — LightGBM (Teste)"),
        horizontal_spacing=0.14,
    )

    # Trace 0: random diagonal reference line (always visible)
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line=dict(color="#94A3B8", dash="dash", width=1.6),
            name="Aleatório (AUC = 0,50)",
            hoverinfo="skip",
            visible=True,
        ),
        row=1,
        col=1,
    )

    meta_list: list[dict[str, object]] = []
    for idx, scen_label in enumerate(scenarios):
        d = details[scen_label]
        is_vis = idx == 0
        class_names: list[str] = d["class_names"]  # type: ignore[assignment]
        cm = np.asarray(d["cm_lgb"], dtype=int)
        cm_pct = 100.0 * cm / cm.sum()
        cm_text = [[f"{cm[r, c]}<br>({cm_pct[r, c]:.1f}%)" for c in range(2)] for r in range(2)]

        fig.add_trace(
            go.Scatter(
                x=np.asarray(d["fpr_lr"]).tolist(),
                y=np.asarray(d["tpr_lr"]).tolist(),
                mode="lines",
                line=dict(color=ACCENT_COLOR, width=2.2, dash="dot"),
                name=f"Logística (AUC = {float(d['auc_lr']):.3f})",
                hovertemplate="FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra>Logística</extra>",
                visible=is_vis,
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=np.asarray(d["fpr_lgb"]).tolist(),
                y=np.asarray(d["tpr_lgb"]).tolist(),
                mode="lines",
                line=dict(color=PRIMARY_COLOR, width=3.0),
                name=f"LightGBM (AUC = {float(d['auc_lgb']):.3f})",
                hovertemplate="FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra>LightGBM</extra>",
                visible=is_vis,
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Heatmap(
                z=cm.tolist(),
                x=[0, 1],
                y=[0, 1],
                text=cm_text,
                texttemplate="<b>%{text}</b>",
                textfont=dict(size=13),
                colorscale="Blues",
                showscale=False,
                hovertemplate="Real: %{y}<br>Previsto: %{x}<br>Estudantes: %{z}<extra></extra>",
                visible=is_vis,
            ),
            row=1,
            col=2,
        )

        short_btn = scen_label.split("(")[0].strip()
        title_text = (
            f"<b>{title}</b><br>"
            f"<sup>{scen_label} · LightGBM: Acurácia = {float(d['acc_lgb'])*100:.1f}% · "
            f"F1 = {float(d['f1_lgb']):.3f} · ROC-AUC = {float(d['auc_lgb']):.4f}</sup>"
        )
        meta_list.append(
            {
                "btn": short_btn,
                "title": title_text,
                "class_names": class_names,
            }
        )

    total_traces = 1 + 3 * len(scenarios)
    buttons = []
    for idx, meta in enumerate(meta_list):
        vis = [True] + [False] * (total_traces - 1)
        vis[1 + 3 * idx] = True
        vis[2 + 3 * idx] = True
        vis[3 + 3 * idx] = True
        buttons.append(
            {
                "label": meta["btn"],
                "method": "update",
                "args": [
                    {"visible": vis},
                    {
                        "title.text": meta["title"],
                        "xaxis2.ticktext": meta["class_names"],
                        "yaxis2.ticktext": meta["class_names"],
                    },
                ],
            }
        )

    first = meta_list[0]
    fig.update_xaxes(title_text="Taxa de Falsos Positivos (FPR)", range=[0, 1], row=1, col=1)
    fig.update_yaxes(title_text="Taxa de Verdadeiros Positivos (TPR)", range=[0, 1.02], row=1, col=1)
    fig.update_xaxes(
        title_text="Classe Prevista",
        tickmode="array",
        tickvals=[0, 1],
        ticktext=first["class_names"],
        row=1,
        col=2,
    )
    fig.update_yaxes(
        title_text="Classe Real",
        tickmode="array",
        tickvals=[0, 1],
        ticktext=first["class_names"],
        autorange="reversed",
        row=1,
        col=2,
    )
    fig.update_layout(
        title=dict(text=first["title"], y=0.96, yanchor="top"),
        updatemenus=[
            {
                "type": "buttons",
                "direction": "right",
                "active": 0,
                "x": 0.0,
                "xanchor": "left",
                "y": 1.19,
                "yanchor": "top",
                "bgcolor": "#F8FAFC",
                "bordercolor": "#CBD5E1",
                "font": {"size": 11},
                "buttons": buttons,
            }
        ],
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0.0),
        template=PLOTLY_TEMPLATE,
        height=510,
        margin=dict(t=135, l=65, r=40, b=95),
    )
    return fig
