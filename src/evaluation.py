"""Evaluation and visualization module for Diabetes Risk Prediction.
Evaluates LightGBM, CatBoost, and XGBoost on the test set using optimal validation thresholds.
Generates comprehensive comparative plots and metrics tables at >=300 DPI.
"""
from typing import Dict, Any, Tuple
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    classification_report
)

from config.config import FIGURES_DIR, METRICS_DIR


def evaluate_binary_model(
    y_true: pd.Series,
    y_probs: np.ndarray,
    threshold: float = 0.5,
    model_name: str = "Model"
) -> Dict[str, Any]:
    """Calculate comprehensive evaluation metrics for binary classification."""
    y_pred = (y_probs >= threshold).astype(int)
    
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_true, y_probs)
    pr_auc = average_precision_score(y_true, y_probs)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    report_dict = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    
    return {
        "model_name": model_name,
        "threshold": threshold,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": {
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp)
        },
        "classification_report": report_dict
    }


def create_comparison_dataframe(
    eval_lgbm: Dict[str, Any], 
    eval_catboost: Dict[str, Any],
    eval_xgboost: Dict[str, Any]
) -> pd.DataFrame:
    """Build standardized comparison DataFrame for all 3 algorithms with 4 decimal places."""
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"]
    lgbm_vals = [
        eval_lgbm["accuracy"],
        eval_lgbm["precision"],
        eval_lgbm["recall"],
        eval_lgbm["f1_score"],
        eval_lgbm["roc_auc"],
        eval_lgbm["pr_auc"]
    ]
    cb_vals = [
        eval_catboost["accuracy"],
        eval_catboost["precision"],
        eval_catboost["recall"],
        eval_catboost["f1_score"],
        eval_catboost["roc_auc"],
        eval_catboost["pr_auc"]
    ]
    xgb_vals = [
        eval_xgboost["accuracy"],
        eval_xgboost["precision"],
        eval_xgboost["recall"],
        eval_xgboost["f1_score"],
        eval_xgboost["roc_auc"],
        eval_xgboost["pr_auc"]
    ]
    
    df = pd.DataFrame({
        "Metric": metrics,
        "LightGBM": [round(v, 4) for v in lgbm_vals],
        "CatBoost": [round(v, 4) for v in cb_vals],
        "XGBoost": [round(v, 4) for v in xgb_vals]
    })
    return df


def plot_f1_comparison(
    eval_lgbm: Dict[str, Any], 
    eval_catboost: Dict[str, Any], 
    eval_xgboost: Dict[str, Any],
    output_dir: Path = FIGURES_DIR
) -> None:
    """1. F1-Score Comparison Bar Chart across 3 algorithms (0 to 1 scale, values labeled)."""
    plt.figure(figsize=(8, 6), dpi=300)
    models = ["LightGBM", "CatBoost", "XGBoost"]
    f1_scores = [eval_lgbm["f1_score"], eval_catboost["f1_score"], eval_xgboost["f1_score"]]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    
    ax = sns.barplot(x=models, y=f1_scores, palette=colors, hue=models, legend=False, width=0.5)
    plt.title("Primary Evaluation Metric: F1-Score Comparison (3 Models)", fontsize=14, fontweight="bold", pad=15)
    plt.ylabel("F1-Score", fontsize=12)
    plt.xlabel("Algorithm", fontsize=12)
    plt.ylim(0, 1.05)
    
    for p in ax.patches:
        val = p.get_height()
        ax.annotate(f"{val:.4f}", 
                    (p.get_x() + p.get_width() / 2., val + 0.02),
                    ha="center", va="bottom", fontsize=12, fontweight="bold", color="#1c2833")
                    
    plt.tight_layout()
    plt.savefig(output_dir / "06_f1_score_comparison.png", dpi=300)
    plt.close()


def plot_overall_metrics_comparison(comparison_df: pd.DataFrame, output_dir: Path = FIGURES_DIR) -> None:
    """2. Grouped bar chart comparing all 6 metrics across 3 models."""
    df_melted = pd.melt(
        comparison_df, 
        id_vars=["Metric"], 
        value_vars=["LightGBM", "CatBoost", "XGBoost"],
        var_name="Model", 
        value_name="Score"
    )
    
    plt.figure(figsize=(13, 6), dpi=300)
    ax = sns.barplot(
        data=df_melted, 
        x="Metric", 
        y="Score", 
        hue="Model", 
        palette={"LightGBM": "#1f77b4", "CatBoost": "#ff7f0e", "XGBoost": "#2ca02c"}
    )
    plt.title("Comprehensive Test Set Performance Metrics Comparison (3 Algorithms)", fontsize=14, fontweight="bold", pad=15)
    plt.ylabel("Score (0.0000 - 1.0000)", fontsize=12)
    plt.xlabel("Evaluation Metric", fontsize=12)
    plt.ylim(0, 1.08)
    plt.legend(title="Model", frameon=True, loc="lower right")
    
    for p in ax.patches:
        height = p.get_height()
        if height > 0:
            ax.annotate(f"{height:.4f}", 
                        (p.get_x() + p.get_width() / 2., height + 0.015),
                        ha="center", va="bottom", fontsize=8, fontweight="bold", rotation=0)
                        
    plt.tight_layout()
    plt.savefig(output_dir / "07_overall_metrics_comparison.png", dpi=300)
    plt.close()


def plot_side_by_side_confusion_matrices(
    eval_lgbm: Dict[str, Any], 
    eval_catboost: Dict[str, Any], 
    eval_xgboost: Dict[str, Any],
    output_dir: Path = FIGURES_DIR
) -> None:
    """3. Side-by-side Confusion Matrix with TP, TN, FP, FN annotated for 3 models."""
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5), dpi=300)
    
    cm_items = [
        (eval_lgbm, "LightGBM", axes[0], "Blues"),
        (eval_catboost, "CatBoost", axes[1], "Oranges"),
        (eval_xgboost, "XGBoost", axes[2], "Greens")
    ]
    
    for eval_dict, name, ax, cmap in cm_items:
        tn = eval_dict["confusion_matrix"]["TN"]
        fp = eval_dict["confusion_matrix"]["FP"]
        fn = eval_dict["confusion_matrix"]["FN"]
        tp = eval_dict["confusion_matrix"]["TP"]
        cm = np.array([[tn, fp], [fn, tp]])
        
        labels = [
            [f"TN\n{tn:,}", f"FP\n{fp:,}"],
            [f"FN\n{fn:,}", f"TP\n{tp:,}"]
        ]
        
        sns.heatmap(
            cm, annot=labels, fmt="", cmap=cmap, cbar=False, ax=ax,
            annot_kws={"fontsize": 12, "fontweight": "bold"},
            xticklabels=["Pred Neg (0)", "Pred Pos (1)"],
            yticklabels=["True Neg (0)", "True Pos (1)"]
        )
        ax.set_title(f"{name}\n(Threshold = {eval_dict['threshold']:.4f})", 
                     fontsize=12, fontweight="bold", pad=10)
        ax.set_ylabel("True Label", fontsize=11)
        ax.set_xlabel("Predicted Label", fontsize=11)
        
    plt.suptitle("Side-by-Side Confusion Matrix on Test Set (LightGBM vs CatBoost vs XGBoost)", 
                 fontsize=14, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(output_dir / "08_confusion_matrix_comparison.png", dpi=300)
    plt.close()


def plot_roc_curve_comparison(
    y_test: pd.Series,
    lgbm_probs: np.ndarray,
    cb_probs: np.ndarray,
    xgb_probs: np.ndarray,
    lgbm_auc: float,
    cb_auc: float,
    xgb_auc: float,
    output_dir: Path = FIGURES_DIR
) -> None:
    """4. ROC Curve Comparison on a single plot for all 3 models."""
    fpr_lgb, tpr_lgb, _ = roc_curve(y_test, lgbm_probs)
    fpr_cb, tpr_cb, _ = roc_curve(y_test, cb_probs)
    fpr_xgb, tpr_xgb, _ = roc_curve(y_test, xgb_probs)
    
    plt.figure(figsize=(8, 7), dpi=300)
    plt.plot(fpr_lgb, tpr_lgb, color="#1f77b4", lw=2.5, label=f"LightGBM (ROC-AUC = {lgbm_auc:.4f})")
    plt.plot(fpr_cb, tpr_cb, color="#ff7f0e", lw=2.5, linestyle="--", label=f"CatBoost (ROC-AUC = {cb_auc:.4f})")
    plt.plot(fpr_xgb, tpr_xgb, color="#2ca02c", lw=2.5, linestyle="-.", label=f"XGBoost (ROC-AUC = {xgb_auc:.4f})")
    plt.plot([0, 1], [0, 1], color="#7f8c8d", lw=1.5, linestyle=":", label="Random Classifier (AUC = 0.5000)")
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    plt.ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=11)
    plt.title("Receiver Operating Characteristic (ROC) Comparison (3 Models)", fontsize=13, fontweight="bold", pad=12)
    plt.legend(loc="lower right", fontsize=10.5, frameon=True)
    plt.tight_layout()
    plt.savefig(output_dir / "09_roc_curve_comparison.png", dpi=300)
    plt.close()


def plot_pr_curve_comparison(
    y_test: pd.Series,
    lgbm_probs: np.ndarray,
    cb_probs: np.ndarray,
    xgb_probs: np.ndarray,
    lgbm_pr_auc: float,
    cb_pr_auc: float,
    xgb_pr_auc: float,
    output_dir: Path = FIGURES_DIR
) -> None:
    """5. Precision-Recall Curve Comparison on a single plot for all 3 models."""
    prec_lgb, rec_lgb, _ = precision_recall_curve(y_test, lgbm_probs)
    prec_cb, rec_cb, _ = precision_recall_curve(y_test, cb_probs)
    prec_xgb, rec_xgb, _ = precision_recall_curve(y_test, xgb_probs)
    baseline = (y_test == 1).sum() / len(y_test)
    
    plt.figure(figsize=(8, 7), dpi=300)
    plt.plot(rec_lgb, prec_lgb, color="#1f77b4", lw=2.5, label=f"LightGBM (PR-AUC / AP = {lgbm_pr_auc:.4f})")
    plt.plot(rec_cb, prec_cb, color="#ff7f0e", lw=2.5, linestyle="--", label=f"CatBoost (PR-AUC / AP = {cb_pr_auc:.4f})")
    plt.plot(rec_xgb, prec_xgb, color="#2ca02c", lw=2.5, linestyle="-.", label=f"XGBoost (PR-AUC / AP = {xgb_pr_auc:.4f})")
    plt.plot([0, 1], [baseline, baseline], color="#7f8c8d", lw=1.5, linestyle=":", label=f"No-Skill Baseline ({baseline:.4f})")
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("Recall", fontsize=11)
    plt.ylabel("Precision", fontsize=11)
    plt.title("Precision-Recall (PR) Curve Comparison (3 Models)", fontsize=13, fontweight="bold", pad=12)
    plt.legend(loc="lower left", fontsize=10.5, frameon=True)
    plt.tight_layout()
    plt.savefig(output_dir / "10_pr_curve_comparison.png", dpi=300)
    plt.close()


def plot_threshold_comparison(
    eval_lgbm: Dict[str, Any], 
    eval_catboost: Dict[str, Any], 
    eval_xgboost: Dict[str, Any],
    output_dir: Path = FIGURES_DIR
) -> None:
    """6. Threshold Comparison Bar Chart across 3 models."""
    plt.figure(figsize=(7, 5), dpi=300)
    models = ["LightGBM", "CatBoost", "XGBoost"]
    thresholds = [eval_lgbm["threshold"], eval_catboost["threshold"], eval_xgboost["threshold"]]
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    
    ax = sns.barplot(x=models, y=thresholds, palette=palette, hue=models, legend=False, width=0.45)
    plt.title("Optimal Decision Threshold Comparison\n(Tuned on Validation Set for Max F1)", fontsize=12, fontweight="bold", pad=12)
    plt.ylabel("Decision Threshold", fontsize=11)
    plt.xlabel("Algorithm", fontsize=11)
    plt.ylim(0, 1.0)
    
    for p in ax.patches:
        val = p.get_height()
        ax.annotate(f"{val:.4f}", 
                    (p.get_x() + p.get_width() / 2., val + 0.02),
                    ha="center", va="bottom", fontsize=11, fontweight="bold")
                    
    plt.tight_layout()
    plt.savefig(output_dir / "11_optimal_threshold_comparison.png", dpi=300)
    plt.close()


def plot_classification_report_heatmap(
    eval_lgbm: Dict[str, Any], 
    eval_catboost: Dict[str, Any], 
    eval_xgboost: Dict[str, Any],
    output_dir: Path = FIGURES_DIR
) -> None:
    """7. Classification Report Comparison Heatmap for 3 models."""
    classes = ["0 (Non-Diabetic)", "1 (Diabetic)", "macro avg", "weighted avg"]
    metrics = ["precision", "recall", "f1-score"]
    
    lgbm_rep = eval_lgbm["classification_report"]
    cb_rep = eval_catboost["classification_report"]
    xgb_rep = eval_xgboost["classification_report"]
    
    def _build_matrix(rep):
        return np.array([
            [rep["0"][m] for m in metrics],
            [rep["1"][m] for m in metrics],
            [rep["macro avg"][m] for m in metrics],
            [rep["weighted avg"][m] for m in metrics]
        ])
    
    lgbm_mat = _build_matrix(lgbm_rep)
    cb_mat = _build_matrix(cb_rep)
    xgb_mat = _build_matrix(xgb_rep)
    
    fig, axes = plt.subplots(1, 3, figsize=(19, 5), dpi=300)
    
    sns.heatmap(lgbm_mat, annot=True, fmt=".4f", cmap="Blues", cbar=False, ax=axes[0],
                xticklabels=metrics, yticklabels=classes, annot_kws={"fontsize": 10, "fontweight": "bold"})
    axes[0].set_title(f"LightGBM\n(Threshold = {eval_lgbm['threshold']:.4f})", fontsize=11, fontweight="bold")
    
    sns.heatmap(cb_mat, annot=True, fmt=".4f", cmap="Oranges", cbar=False, ax=axes[1],
                xticklabels=metrics, yticklabels=classes, annot_kws={"fontsize": 10, "fontweight": "bold"})
    axes[1].set_title(f"CatBoost\n(Threshold = {eval_catboost['threshold']:.4f})", fontsize=11, fontweight="bold")
    
    sns.heatmap(xgb_mat, annot=True, fmt=".4f", cmap="Greens", cbar=False, ax=axes[2],
                xticklabels=metrics, yticklabels=classes, annot_kws={"fontsize": 10, "fontweight": "bold"})
    axes[2].set_title(f"XGBoost\n(Threshold = {eval_xgboost['threshold']:.4f})", fontsize=11, fontweight="bold")
    
    plt.suptitle("Classification Report Metrics per Class (Test Set: LightGBM vs CatBoost vs XGBoost)", 
                 fontsize=13, fontweight="bold", y=1.03)
    plt.tight_layout()
    plt.savefig(output_dir / "12_classification_report_heatmap.png", dpi=300)
    plt.close()
