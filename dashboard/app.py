from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import yaml
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

DEFAULT_DATA_PATH = Path("data/processed/model_predictions.csv")
PREDICTION_COLUMNS = ["iforest_pred", "dbscan_pred"]
ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))


@st.cache_data
def load_predictions(data_path: str) -> pd.DataFrame:
    """Load prediction output data for dashboard rendering."""
    path = Path(data_path)
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(f"Prediction file not found: {path}")
    return pd.read_csv(path)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute binary classification metrics."""
    metrics = {
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    if np.unique(y_true).size == 2:
        metrics["roc_auc"] = roc_auc_score(y_true, y_pred)
    else:
        metrics["roc_auc"] = float("nan")
    return metrics


def comparison_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Build model comparison table from predictions."""
    y_true = df["Class"].values
    rows: list[dict[str, float | str]] = []

    for column in PREDICTION_COLUMNS:
        y_pred = df[column].values
        m = compute_metrics(y_true, y_pred)
        rows.append(
            {
                "model": "Isolation Forest" if column == "iforest_pred" else "DBSCAN",
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "roc_auc": m["roc_auc"],
                "anomalies": int(y_pred.sum()),
            }
        )

    return pd.DataFrame(rows).sort_values("f1", ascending=False).reset_index(drop=True)


@st.cache_data
def load_raw_reference_data() -> pd.DataFrame:
    """Load raw reference data for training and input schema."""
    config_path = ROOT / "config.yaml"
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    raw_path = ROOT / config["data"]["raw_path"]
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {raw_path}")
    return pd.read_csv(raw_path)


@st.cache_resource
def build_live_detector() -> tuple[StandardScaler, IsolationForest, list[str], pd.Series]:
    """Train an Isolation Forest detector and return inference components."""
    config_path = ROOT / "config.yaml"
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    raw_df = load_raw_reference_data()
    feature_columns = [col for col in raw_df.columns if col != "Class"]

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(raw_df[feature_columns])

    if_cfg = config["model"]["isolation_forest"]
    random_state = config["model"]["random_state"]
    model = IsolationForest(
        n_estimators=if_cfg["n_estimators"],
        contamination=if_cfg["contamination"],
        max_samples=if_cfg["max_samples"],
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(x_scaled)
    defaults = raw_df[feature_columns].median(numeric_only=True)
    return scaler, model, feature_columns, defaults


def score_transactions(input_df: pd.DataFrame) -> pd.DataFrame:
    """Score incoming transaction rows using trained Isolation Forest."""
    scaler, model, feature_columns, _ = build_live_detector()

    missing_cols = [col for col in feature_columns if col not in input_df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    ordered = input_df[feature_columns].copy()
    x_scaled = scaler.transform(ordered)
    raw_pred = model.predict(x_scaled)
    anomaly_score = -model.decision_function(x_scaled)

    result = ordered.copy()
    result["prediction"] = np.where(raw_pred == -1, 1, 0)
    result["label"] = np.where(result["prediction"] == 1, "Anomaly", "Normal")
    result["anomaly_score"] = anomaly_score
    return result


def main() -> None:
    """Render Streamlit dashboard."""
    st.set_page_config(
        page_title="Fraud Anomaly Dashboard",
        page_icon="chart_with_upwards_trend",
        layout="wide",
    )

    st.title("Credit Card Fraud Anomaly Dashboard")
    st.caption("Interactive comparison of Isolation Forest and DBSCAN predictions.")

    with st.sidebar:
        st.header("Data Source")
        path_input = st.text_input("Predictions file", str(DEFAULT_DATA_PATH))
        st.caption("Expected columns: Class, iforest_pred, dbscan_pred")

    try:
        df = load_predictions(path_input)
    except Exception as exc:  # noqa: BLE001
        st.error(str(exc))
        st.info("Generate predictions with: python reports/build_reports.py")
        return

    missing_required = [
        col for col in ["Class", *PREDICTION_COLUMNS] if col not in df.columns
    ]
    if missing_required:
        st.error(f"Missing required columns: {missing_required}")
        return

    y_true = df["Class"].values

    st.subheader("Dataset Snapshot")
    kpi1, kpi2, kpi3 = st.columns(3)
    kpi1.metric("Rows", f"{len(df):,}")
    kpi2.metric("Fraud Cases", f"{int(df['Class'].sum()):,}")
    kpi3.metric("Fraud Ratio", f"{df['Class'].mean() * 100:.3f}%")

    tabs = st.tabs(["Model Comparison", "Model Detail", "Data Explorer", "Live Detection"])

    with tabs[0]:
        comp_df = comparison_frame(df)
        best_model = comp_df.iloc[0]["model"]
        st.success(f"Best model by F1: {best_model}")

        st.dataframe(
            comp_df.style.format(
                {
                    "precision": "{:.4f}",
                    "recall": "{:.4f}",
                    "f1": "{:.4f}",
                    "roc_auc": "{:.4f}",
                }
            ),
            use_container_width=True,
        )

        roc_df = pd.DataFrame(
            {
                "model": ["Isolation Forest", "DBSCAN"],
                "roc_auc": [
                    float(comp_df.loc[comp_df["model"] == "Isolation Forest", "roc_auc"].iloc[0]),
                    float(comp_df.loc[comp_df["model"] == "DBSCAN", "roc_auc"].iloc[0]),
                ],
            }
        )
        st.plotly_chart(
            px.bar(roc_df, x="model", y="roc_auc", title="ROC-AUC by Model", text_auto=".3f"),
            use_container_width=True,
        )

    with tabs[1]:
        selected_model = st.selectbox(
            "Select model",
            options=PREDICTION_COLUMNS,
            format_func=lambda x: "Isolation Forest" if x == "iforest_pred" else "DBSCAN",
        )
        y_pred = df[selected_model].values
        m = compute_metrics(y_true, y_pred)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Precision", f"{m['precision']:.4f}")
        m2.metric("Recall", f"{m['recall']:.4f}")
        m3.metric("F1", f"{m['f1']:.4f}")
        m4.metric("ROC-AUC", f"{m['roc_auc']:.4f}")

        cm = confusion_matrix(y_true, y_pred)
        cm_df = pd.DataFrame(cm, index=["Actual 0", "Actual 1"], columns=["Pred 0", "Pred 1"])
        st.plotly_chart(
            px.imshow(
                cm_df,
                text_auto=True,
                color_continuous_scale="Blues",
                title="Confusion Matrix",
            ),
            use_container_width=True,
        )

    with tabs[2]:
        feature_columns = [c for c in df.columns if c not in ["Class", *PREDICTION_COLUMNS]]
        if len(feature_columns) < 2:
            st.warning("Not enough feature columns to plot scatter view.")
            return

        c1, c2 = st.columns(2)
        x_col = c1.selectbox("X axis", feature_columns, index=0)
        y_col = c2.selectbox("Y axis", feature_columns, index=1)

        color_choice = st.radio(
            "Color by",
            options=["iforest_pred", "dbscan_pred", "Class"],
            horizontal=True,
        )

        fig = px.scatter(
            df,
            x=x_col,
            y=y_col,
            color=df[color_choice].astype(str),
            opacity=0.65,
            title=f"Scatter: {x_col} vs {y_col}",
            labels={"color": color_choice},
        )
        st.plotly_chart(fig, use_container_width=True)

        anomalies_only = st.checkbox("Show anomalies only (selected color source == 1)")
        if anomalies_only:
            filtered = df[df[color_choice] == 1]
            st.dataframe(filtered.head(200), use_container_width=True)
        else:
            st.dataframe(df.head(200), use_container_width=True)

    with tabs[3]:
        st.subheader("Detect Anomaly for Your Transaction")
        st.caption(
            "Use raw feature values (Time, V1..V28, Amount). "
            "The model scales input internally before prediction."
        )

        try:
            _, _, feature_columns, defaults = build_live_detector()
        except Exception as exc:  # noqa: BLE001
            st.error(str(exc))
            st.info("Ensure data/raw/creditcard.csv exists and config.yaml paths are valid.")
            return

        mode = st.radio("Input mode", options=["Upload CSV", "Manual Entry"], horizontal=True)

        if mode == "Upload CSV":
            uploaded = st.file_uploader("Upload transaction CSV", type=["csv"])
            if uploaded is not None:
                incoming = pd.read_csv(uploaded)
                st.write("Preview")
                st.dataframe(incoming.head(10), use_container_width=True)

                if st.button("Detect anomalies from uploaded CSV"):
                    try:
                        scored = score_transactions(incoming)
                    except Exception as exc:  # noqa: BLE001
                        st.error(str(exc))
                    else:
                        st.success("Detection complete")
                        st.dataframe(scored, use_container_width=True)
                        anomaly_count = int(scored["prediction"].sum())
                        st.metric("Anomalies detected", anomaly_count)

        else:
            st.write("Enter one transaction:")
            entry: dict[str, float] = {}
            grid = st.columns(3)
            for idx, col in enumerate(feature_columns):
                default_value = float(defaults.get(col, 0.0))
                entry[col] = grid[idx % 3].number_input(
                    col,
                    value=default_value,
                    format="%.6f",
                )

            if st.button("Detect anomaly for entered transaction"):
                try:
                    incoming = pd.DataFrame([entry])
                    scored = score_transactions(incoming)
                except Exception as exc:  # noqa: BLE001
                    st.error(str(exc))
                else:
                    row = scored.iloc[0]
                    if int(row["prediction"]) == 1:
                        st.error(
                            f"Prediction: {row['label']} (score={row['anomaly_score']:.6f})"
                        )
                    else:
                        st.success(
                            f"Prediction: {row['label']} (score={row['anomaly_score']:.6f})"
                        )
                    st.dataframe(scored, use_container_width=True)


if __name__ == "__main__":
    main()
