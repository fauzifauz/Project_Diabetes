"""Clinical Validation & Clinical Safety Override Module.
Implements clinical diagnostic epidemiology statistics and ADA (American Diabetes Association)
clinical override rules for Diabetes risk classification.

Standards:
- ADA Standards of Care in Diabetes (2024)
- PERKENI (Perkumpulan Endokrinologi Indonesia)
"""
from typing import Dict, Any, Tuple, List, Optional
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import joblib

from config.config import FIGURES_DIR, METRICS_DIR, MODELS_DIR


# ==============================================================================
# 1. CLINICAL DIAGNOSTIC EPIDEMIOLOGY METRICS
# ==============================================================================

def compute_clinical_diagnostic_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model"
) -> Dict[str, Any]:
    """Compute comprehensive medical diagnostic statistics with 95% Confidence Intervals.
    
    Metrics:
    - Sensitivity (TPR / Recall Kelas 1)
    - Specificity (TNR / Recall Kelas 0)
    - Positive Predictive Value (PPV / Precision Kelas 1)
    - Negative Predictive Value (NPV)
    - Positive Likelihood Ratio (LR+)
    - Negative Likelihood Ratio (LR-)
    - Diagnostic Odds Ratio (DOR)
    - Number Needed to Diagnose (NND)
    - Prevalence
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    total = tp + tn + fp + fn
    prevalence = (tp + fn) / total
    
    # Sensitivity & Specificity
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    # PPV & NPV
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    
    # Likelihood Ratios
    # LR+ = Sensitivity / (1 - Specificity) = TP rate / FP rate
    one_minus_spec = 1.0 - specificity
    lr_plus = (sensitivity / one_minus_spec) if one_minus_spec > 1e-9 else np.nan
    
    # LR- = (1 - Sensitivity) / Specificity = FN rate / TN rate
    lr_minus = ((1.0 - sensitivity) / specificity) if specificity > 1e-9 else np.nan
    
    # Diagnostic Odds Ratio: DOR = LR+ / LR- = (TP * TN) / (FP * FN)
    dor = (tp * tn) / (fp * fn) if (fp * fn) > 0 else np.nan
    
    # Number Needed to Diagnose: NND = 1 / (Sensitivity - (1 - Specificity))
    youden_j = sensitivity + specificity - 1.0
    nnd = (1.0 / youden_j) if youden_j > 1e-9 else np.nan
    
    # Standard Errors & 95% CI (Wilson or Wald approximation)
    def calc_ci(p: float, n: int) -> Tuple[float, float]:
        if n == 0:
            return (0.0, 0.0)
        z = 1.96
        se = np.sqrt((p * (1.0 - p)) / n)
        return (max(0.0, p - z * se), min(1.0, p + z * se))
    
    sens_ci = calc_ci(sensitivity, tp + fn)
    spec_ci = calc_ci(specificity, tn + fp)
    ppv_ci = calc_ci(ppv, tp + fp)
    npv_ci = calc_ci(npv, tn + fn)
    
    return {
        "model_name": model_name,
        "total_samples": int(total),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "prevalence": float(prevalence),
        "sensitivity": float(sensitivity),
        "sensitivity_ci95": sens_ci,
        "specificity": float(specificity),
        "specificity_ci95": spec_ci,
        "ppv": float(ppv),
        "ppv_ci95": ppv_ci,
        "npv": float(npv),
        "npv_ci95": npv_ci,
        "lr_plus": float(lr_plus) if not np.isnan(lr_plus) else None,
        "lr_minus": float(lr_minus) if not np.isnan(lr_minus) else None,
        "dor": float(dor) if not np.isnan(dor) else None,
        "nnd": float(nnd) if not np.isnan(nnd) else None,
        "youden_index": float(youden_j)
    }


def create_clinical_metrics_table(
    eval_lgbm_clin: Dict[str, Any],
    eval_cb_clin: Dict[str, Any],
    eval_xgb_clin: Dict[str, Any]
) -> pd.DataFrame:
    """Create a publication-standard Clinical Diagnostic Statistics comparison DataFrame."""
    metrics_list = [
        ("Sensitivity (True Positive Rate)", "sensitivity", "%"),
        ("Specificity (True Negative Rate)", "specificity", "%"),
        ("Positive Predictive Value (PPV)", "ppv", "%"),
        ("Negative Predictive Value (NPV)", "npv", "%"),
        ("Positive Likelihood Ratio (LR+)", "lr_plus", "ratio"),
        ("Negative Likelihood Ratio (LR-)", "lr_minus", "ratio"),
        ("Diagnostic Odds Ratio (DOR)", "dor", "ratio"),
        ("Youden's J Index", "youden_index", "val"),
        ("Number Needed to Diagnose (NND)", "nnd", "val"),
        ("True Positives (TP)", "tp", "int"),
        ("False Negatives (FN - Terlewat)", "fn", "int"),
        ("False Positives (FP - Alarm Palsu)", "fp", "int"),
        ("True Negatives (TN)", "tn", "int"),
    ]
    
    rows = []
    for label, key, mtype in metrics_list:
        def fmt(val):
            if val is None or (isinstance(val, float) and np.isnan(val)):
                return "N/A"
            if mtype == "%":
                return f"{val:.4f} ({val*100:.2f}%)"
            elif mtype == "ratio":
                return f"{val:.2f}"
            elif mtype == "int":
                return f"{val:,}"
            else:
                return f"{val:.4f}"
        
        rows.append({
            "Clinical Diagnostic Metric": label,
            "LightGBM": fmt(eval_lgbm_clin[key]),
            "CatBoost": fmt(eval_cb_clin[key]),
            "XGBoost": fmt(eval_xgb_clin[key])
        })
        
    df_table = pd.DataFrame(rows)
    return df_table


# ==============================================================================
# 2. CLINICAL SAFETY OVERRIDE ENGINE (ADA 2024 GUIDELINES)
# ==============================================================================

# Clinical thresholds based on ADA 2024 & PERKENI guidelines:
HBA1C_DIABETES_THRESHOLD = 6.5        # HbA1c >= 6.5% is diagnostic for diabetes
GLUCOSE_DIABETES_THRESHOLD = 200.0    # Random blood glucose >= 200 mg/dL is diagnostic

def apply_clinical_override(
    df_features: pd.DataFrame,
    ml_probabilities: np.ndarray,
    ml_threshold: float,
    hba1c_limit: float = HBA1C_DIABETES_THRESHOLD,
    glucose_limit: float = GLUCOSE_DIABETES_THRESHOLD
) -> Dict[str, Any]:
    """Apply Clinical Practice Safety Override Rules on top of ML predictions.
    
    Safety Rule (ADA 2024 / PERKENI):
    Regardless of ML probability output, if a patient has:
        - HbA1c >= 6.5% OR
        - Blood Glucose >= 200 mg/dL
    Then the final diagnostic decision MUST be OVERRIDDEN to positive (Diabetes=1).
    This prevents fatal False Negatives in high-risk patients.
    
    Returns:
        Dict containing original predictions, overridden predictions, and audit log.
    """
    ml_probs = np.asarray(ml_probabilities)
    ml_preds = (ml_probs >= ml_threshold).astype(int)
    
    # Check clinical override conditions
    hba1c_series = df_features["HbA1c_level"].values
    glucose_series = df_features["blood_glucose_level"].values
    
    override_condition = (hba1c_series >= hba1c_limit) | (glucose_series >= glucose_limit)
    
    # Count how many False Negatives are overridden
    # Override takes effect when ML says 0 (Negative) but clinical criteria say 1 (Positive)
    overridden_mask = (ml_preds == 0) & override_condition
    overridden_count = int(overridden_mask.sum())
    
    # Final decision with Clinical Guardrail
    final_preds = ml_preds.copy()
    final_preds[override_condition] = 1
    
    return {
        "ml_predictions": ml_preds,
        "final_predictions": final_preds,
        "overridden_mask": overridden_mask,
        "overridden_count": overridden_count,
        "override_trigger_total": int(override_condition.sum()),
        "hba1c_limit": hba1c_limit,
        "glucose_limit": glucose_limit
    }


def evaluate_clinical_override_impact(
    y_true: np.ndarray,
    df_test_raw: pd.DataFrame,
    ml_probs: np.ndarray,
    ml_threshold: float,
    model_name: str = "Model"
) -> Dict[str, Any]:
    """Evaluate performance before and after Clinical Safety Override."""
    y_true = np.asarray(y_true).astype(int)
    
    # Baseline (Before Override)
    base_metrics = compute_clinical_diagnostic_metrics(
        y_true, (ml_probs >= ml_threshold).astype(int), model_name=f"{model_name} (Pure ML)"
    )
    
    # After Override
    override_res = apply_clinical_override(df_test_raw, ml_probs, ml_threshold)
    post_metrics = compute_clinical_diagnostic_metrics(
        y_true, override_res["final_predictions"], model_name=f"{model_name} (+ Clinical Override)"
    )
    
    # Quantify improvements
    rescued_true_positives = int(
        (override_res["overridden_mask"] & (y_true == 1)).sum()
    )
    unintended_false_positives = int(
        (override_res["overridden_mask"] & (y_true == 0)).sum()
    )
    
    delta_sensitivity = post_metrics["sensitivity"] - base_metrics["sensitivity"]
    delta_specificity = post_metrics["specificity"] - base_metrics["specificity"]
    delta_fn = base_metrics["fn"] - post_metrics["fn"]
    
    return {
        "model_name": model_name,
        "baseline": base_metrics,
        "post_override": post_metrics,
        "total_overridden": override_res["overridden_count"],
        "rescued_patients_tp": rescued_true_positives,
        "unintended_fp": unintended_false_positives,
        "delta_sensitivity": delta_sensitivity,
        "delta_specificity": delta_specificity,
        "delta_fn_reduced": delta_fn
    }


# ==============================================================================
# 3. CLINICAL RISK STRATIFICATION
# ==============================================================================

def assign_clinical_risk_tier(
    probability: float,
    hba1c: float,
    glucose: float
) -> Tuple[str, str, str]:
    """Categorize patient into a 4-tier medical risk tier with clinical recommendations.
    
    Returns:
        Tuple[str, str, str]: (tier_name, color_code, clinical_action)
    """
    # Safety Override trigger
    if hba1c >= HBA1C_DIABETES_THRESHOLD or glucose >= GLUCOSE_DIABETES_THRESHOLD:
        return (
            "Kritis / Positif Definitif (Clinical Override)",
            "#9B2C2C", # Deep Crimson
            "Rujuk segera ke dokter spesialis penyakit dalam (Sp.PD) untuk konfirmasi diagnosis dan penanganan glikemik intensif."
        )
    elif probability >= 0.70:
        return (
            "Risiko Sangat Tinggi (High Risk)",
            "#C53030", # Red
            "Pemeriksaan laboratorium lanjutan (OGTT/TTGO), evaluasi komplikasi, dan konsultasi endokrin."
        )
    elif probability >= 0.30:
        return (
            "Risiko Sedang / Waspada (Pre-Diabetes / Moderate)",
            "#DD6B20", # Orange
            "Intervensi gaya hidup intensif, diet rendah indeks glikemik, monitoring glukosa tiap 3-6 bulan."
        )
    else:
        return (
            "Risiko Rendah / Normal (Low Risk)",
            "#2F855A", # Green
            "Pertahankan pola makan sehat, aktivitas fisik rutin minimal 150 menit/minggu, skrining tahunan."
        )


# ==============================================================================
# 4. VISUALIZATION FUNCTIONS FOR CLINICAL VALIDATION
# ==============================================================================

def plot_clinical_diagnostic_comparison(
    eval_lgbm_clin: Dict[str, Any],
    eval_cb_clin: Dict[str, Any],
    eval_xgb_clin: Dict[str, Any],
    output_dir: Path = FIGURES_DIR
) -> None:
    """Plot radar or grouped bar chart comparing clinical sensitivity, specificity, PPV, NPV."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    metrics = ["Sensitivity", "Specificity", "PPV", "NPV", "Youden's J"]
    keys    = ["sensitivity", "specificity", "ppv", "npv", "youden_index"]
    
    lgb_vals = [eval_lgbm_clin[k] for k in keys]
    cb_vals  = [eval_cb_clin[k] for k in keys]
    xgb_vals = [eval_xgb_clin[k] for k in keys]
    
    x = np.arange(len(metrics))
    width = 0.26
    
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=300)
    rects1 = ax.bar(x - width, lgb_vals, width, label="LightGBM", color="#2b5c8f")
    rects2 = ax.bar(x,         cb_vals,  width, label="CatBoost", color="#d95f02")
    rects3 = ax.bar(x + width, xgb_vals, width, label="XGBoost",  color="#2ca02c")
    
    ax.set_ylabel("Nilai Metrik Klinis (0.0 - 1.0)", fontsize=11, fontweight="bold")
    ax.set_title("Perbandingan Metrik Diagnostik Epidemiologi Klinis\n(20.000 Sampel Data Uji)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 1.15)
    ax.legend(frameon=True, fontsize=10, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f"{height:.4f}",
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8, rotation=45)
    
    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)
    
    plt.tight_layout()
    plt.savefig(output_dir / "22_clinical_diagnostic_metrics_comparison.png", dpi=300)
    plt.close()


def plot_clinical_override_impact(
    override_impact_lgb: Dict[str, Any],
    override_impact_cb: Dict[str, Any],
    override_impact_xgb: Dict[str, Any],
    output_dir: Path = FIGURES_DIR
) -> None:
    """Visualize before-and-after comparison of Sensitivity and False Negatives reduction."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    models = ["LightGBM", "CatBoost", "XGBoost"]
    impacts = [override_impact_lgb, override_impact_cb, override_impact_xgb]
    
    sens_before = [imp["baseline"]["sensitivity"] * 100 for imp in impacts]
    sens_after  = [imp["post_override"]["sensitivity"] * 100 for imp in impacts]
    
    fn_before = [imp["baseline"]["fn"] for imp in impacts]
    fn_after  = [imp["post_override"]["fn"] for imp in impacts]
    rescued   = [imp["rescued_patients_tp"] for imp in impacts]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=300)
    
    x = np.arange(len(models))
    w = 0.35
    
    # Subplot 1: Sensitivity Before vs After Override
    ax1.bar(x - w/2, sens_before, w, label="Sebelum Override (Pure ML)", color="#718096")
    ax1.bar(x + w/2, sens_after,  w, label="Setelah Clinical Override (ADA)", color="#3182CE")
    ax1.set_ylabel("Sensitivitas Medis (%)", fontsize=11, fontweight="bold")
    ax1.set_title("Peningkatan Sensitivitas Pasca-Clinical Override", fontsize=12, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=10, fontweight="bold")
    ax1.set_ylim(50, 105)
    ax1.legend(loc="lower right")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    for i in range(len(models)):
        ax1.text(x[i] - w/2, sens_before[i] + 1, f"{sens_before[i]:.2f}%", ha="center", fontsize=8.5)
        ax1.text(x[i] + w/2, sens_after[i] + 1, f"{sens_after[i]:.2f}%\n(+{sens_after[i]-sens_before[i]:.2f}%)", ha="center", fontsize=8.5, color="#1A365D", fontweight="bold")
        
    # Subplot 2: False Negatives Reduction
    ax2.bar(x - w/2, fn_before, w, label="False Negatives Awal (Pasien Terlewat)", color="#E53E3E")
    ax2.bar(x + w/2, fn_after,  w, label="False Negatives Akhir (Tersisa)", color="#38A169")
    ax2.set_ylabel("Jumlah Pasien Positif yang Terlewat (FN)", fontsize=11, fontweight="bold")
    ax2.set_title("Reduksi Kasus False Negatives (Penyelamatan Pasien)", fontsize=12, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, fontsize=10, fontweight="bold")
    ax2.legend(loc="upper right")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for i in range(len(models)):
        ax2.text(x[i] - w/2, fn_before[i] + 10, f"{fn_before[i]}", ha="center", fontsize=9)
        ax2.text(x[i] + w/2, fn_after[i] + 10, f"{fn_after[i]}\n(Diselamatkan: {rescued[i]})", ha="center", fontsize=8.5, color="#22543D", fontweight="bold")
        
    plt.suptitle("Validasi Klinis: Efektivitas Hak Veto Medis (Clinical Safety Override Engine)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / "23_clinical_override_safety_impact.png", dpi=300)
    plt.close()


def plot_risk_stratification_distribution(
    probabilities: np.ndarray,
    df_raw: pd.DataFrame,
    output_dir: Path = FIGURES_DIR,
    filename: str = "24_clinical_risk_stratification.png"
) -> pd.DataFrame:
    """Plot risk stratification distribution bar chart."""
    output_dir.mkdir(parents=True, exist_ok=True)
    
    tiers = []
    for p, h, g in zip(probabilities, df_raw["HbA1c_level"], df_raw["blood_glucose_level"]):
        tier, _, _ = assign_clinical_risk_tier(p, h, g)
        tiers.append(tier)
        
    df_tiers = pd.Series(tiers).value_counts()
    
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
    color_map = {
        "Kritis / Positif Definitif (Clinical Override)": "#9B2C2C",
        "Risiko Sangat Tinggi (High Risk)": "#C53030",
        "Risiko Sedang / Waspada (Pre-Diabetes / Moderate)": "#DD6B20",
        "Risiko Rendah / Normal (Low Risk)": "#2F855A"
    }
    
    colors = [color_map.get(t, "#4A5568") for t in df_tiers.index]
    bars = ax.barh(df_tiers.index, df_tiers.values, color=colors, edgecolor="black", linewidth=0.5)
    
    total = len(df_raw)
    for bar in bars:
        w = bar.get_width()
        pct = (w / total) * 100
        ax.text(w + total*0.01, bar.get_y() + bar.get_height()/2, f"{int(w):,} ({pct:.2f}%)", va="center", fontsize=9, fontweight="bold")
        
    ax.set_xlabel("Jumlah Pasien", fontsize=11, fontweight="bold")
    ax.set_title("Stratifikasi Risiko Medis Pasien (Clinical Risk Tiering)\nTotal 20.000 Sampel Uji", fontsize=12, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=300)
    plt.close()
    
    return pd.DataFrame({"Kategori_Risiko": df_tiers.index, "Jumlah_Pasien": df_tiers.values, "Persentase": (df_tiers.values/total)*100})
