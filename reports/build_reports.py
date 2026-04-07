"""Build report artifacts: predictions, figures, and presentation deck."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
from pptx import Presentation
from pptx.util import Inches

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.preprocess import run_preprocessing
from src.model import fit_predict_dbscan, fit_predict_isolation_forest
from src.evaluate import compare_models, evaluate_predictions
from src.visualize import plot_anomaly_scatter, plot_roc_curve


def main() -> None:
    config_path = ROOT / "config.yaml"
    processed_path = run_preprocessing(config_path)

    df = pd.read_csv(processed_path)
    # DBSCAN is expensive on the full dataset; use a fixed sample for comparison.
    sample_df = df.sample(n=min(2000, len(df)), random_state=42).reset_index(drop=True)

    y_true = sample_df["Class"].values
    y_if = fit_predict_isolation_forest(sample_df, config_path)
    y_db = fit_predict_dbscan(sample_df, config_path)

    pred_df = sample_df.copy()
    pred_df["iforest_pred"] = y_if
    pred_df["dbscan_pred"] = y_db

    pred_path = ROOT / "data" / "processed" / "model_predictions.csv"
    pred_df.to_csv(pred_path, index=False)

    figures_dir = ROOT / "reports" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    feature_df = pred_df.drop(columns=["iforest_pred", "dbscan_pred"])
    scatter_path = plot_anomaly_scatter(feature_df, y_if, figures_dir / "iforest_scatter.png")
    roc_if_path = plot_roc_curve(y_true, y_if, figures_dir / "iforest_roc.png")
    roc_db_path = plot_roc_curve(y_true, y_db, figures_dir / "dbscan_roc.png")

    if_metrics = evaluate_predictions(y_true, y_if)
    db_metrics = evaluate_predictions(y_true, y_db)
    summary = compare_models({"IsolationForest": if_metrics, "DBSCAN": db_metrics})

    ppt_path = ROOT / "reports" / "anomaly_detection_deck.pptx"
    build_deck(
        ppt_path,
        summary,
        if_metrics,
        db_metrics,
        scatter_path,
        roc_if_path,
        roc_db_path,
    )

    print(f"Predictions: {pred_path}")
    print(f"Figures: {scatter_path}, {roc_if_path}, {roc_db_path}")
    print(f"Deck: {ppt_path}")


def build_deck(
    output_path: Path,
    summary: dict,
    if_metrics: dict[str, float],
    db_metrics: dict[str, float],
    scatter_path: Path,
    roc_if_path: Path,
    roc_db_path: Path,
) -> None:
    """Create an updated project presentation deck with latest features."""
    prs = Presentation()

    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.shapes.title.text = "Credit Card Anomaly Detection"
    slide.placeholders[1].text = (
        "Isolation Forest vs DBSCAN\n"
        "Dashboard + live anomaly scoring + hook security updates"
    )

    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Problem, Data, and Approach"
    body = slide.placeholders[1].text_frame
    body.text = "Goal: Detect fraudulent transactions from highly imbalanced data."
    body.add_paragraph().text = "Pipeline: preprocess -> model -> evaluate -> visualize"
    body.add_paragraph().text = "Models: Isolation Forest and DBSCAN"
    body.add_paragraph().text = "Comparison sample size for runtime practicality: 2,000 rows"

    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "What Was Added"
    body = slide.placeholders[1].text_frame
    body.text = "Interactive Streamlit dashboard (dashboard/app.py)"
    body.add_paragraph().text = "Live Detection tab: manual entry + CSV upload for new transactions"
    body.add_paragraph().text = "Auto-generated report artifacts via reports/build_reports.py"
    body.add_paragraph().text = "PreToolUse hook hardening: blocks writes to data/raw"

    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Model Metrics"
    tf = slide.placeholders[1].text_frame
    tf.text = (
        f"Isolation Forest - Precision: {if_metrics['precision']:.4f}, "
        f"Recall: {if_metrics['recall']:.4f}, F1: {if_metrics['f1']:.4f}, "
        f"ROC-AUC: {if_metrics['roc_auc']:.4f}"
    )
    tf.add_paragraph().text = (
        f"DBSCAN - Precision: {db_metrics['precision']:.4f}, "
        f"Recall: {db_metrics['recall']:.4f}, F1: {db_metrics['f1']:.4f}, "
        f"ROC-AUC: {db_metrics['roc_auc']:.4f}"
    )
    tf.add_paragraph().text = f"Best model by F1: {summary['best_model']}"

    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = "Visual Outputs"
    if scatter_path.exists():
        slide.shapes.add_picture(str(scatter_path), Inches(0.5), Inches(1.2), width=Inches(4.2))
    if roc_if_path.exists():
        slide.shapes.add_picture(str(roc_if_path), Inches(5.0), Inches(1.2), width=Inches(4.2))

    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = "DBSCAN ROC and Interpretation"
    if roc_db_path.exists():
        slide.shapes.add_picture(str(roc_db_path), Inches(0.8), Inches(1.3), width=Inches(5.2))
    textbox = slide.shapes.add_textbox(Inches(6.1), Inches(1.6), Inches(3.1), Inches(3.2))
    tf = textbox.text_frame
    tf.text = "Notes"
    tf.add_paragraph().text = "ROC-AUC is compared across both models on the same sampled slice."
    tf.add_paragraph().text = "Isolation Forest is used for live prediction on unseen cards."
    tf.add_paragraph().text = "DBSCAN remains useful for exploratory clustering behavior."

    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Dashboard and Live Detection Workflow"
    tf = slide.placeholders[1].text_frame
    tf.text = "Open dashboard: streamlit run dashboard/app.py"
    tf.add_paragraph().text = "Model Comparison tab: benchmark metrics and confusion matrix"
    tf.add_paragraph().text = "Live Detection tab: submit a new card transaction"
    tf.add_paragraph().text = "Input modes: CSV batch scoring or one-row manual entry"
    tf.add_paragraph().text = "Output: prediction label (Anomaly/Normal) + anomaly score"

    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Security Guardrails (Hooks)"
    tf = slide.placeholders[1].text_frame
    tf.text = "Protected raw folder policy enforced by PreToolUse hook"
    tf.add_paragraph().text = "Blocks file writes to data/raw from tool and terminal pathways"
    tf.add_paragraph().text = "User-facing deny message: 'You don't have access to this folder as the hook triggered'"
    tf.add_paragraph().text = "Outcome: raw input remains immutable, processed outputs stay in data/processed"

    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Next Steps"
    tf = slide.placeholders[1].text_frame
    tf.text = "Improve live detection with probability calibration and alert thresholds"
    tf.add_paragraph().text = "Add model persistence and versioning for reproducible serving"
    tf.add_paragraph().text = "Integrate dashboard authentication and audit logs"
    tf.add_paragraph().text = "Expand evaluation with PR-AUC and false-positive cost curves"

    prs.save(output_path)


if __name__ == "__main__":
    main()
