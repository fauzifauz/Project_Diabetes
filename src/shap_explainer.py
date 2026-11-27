"""SHAP Explainability and Interpretability module.
Implements TreeExplainer for LightGBM, CatBoost, and XGBoost with dimension-safe handling for binary positive class (diabetes=1).
Produces beeswarm, bar importance, waterfall, and 3-model cross comparison plots.
"""
from typing import Dict, Any, Tuple, List, Union
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from config.config import FIGURES_DIR, CATEGORICAL_FEATURES, NUMERICAL_FEATURES


def extract_positive_class_shap_values(shap_raw: Any) -> np.ndarray:
    """Robustly extract 2D numpy array of SHAP values for positive class (diabetes=1).
    
    Handles:
    - shap.Explanation object with 2D or 3D values
    - list of numpy arrays [class_0, class_1]
    - 3D numpy array (n_samples, n_features, 2)
    - 2D numpy array (n_samples, n_features)
    """
    if hasattr(shap_raw, "values"):
        vals = shap_raw.values
    else:
        vals = shap_raw
        
    if isinstance(vals, list):
        if len(vals) == 2:
            return np.array(vals[1])
        return np.array(vals[0])
    
    vals_arr = np.array(vals)
    if vals_arr.ndim == 3 and vals_arr.shape[2] == 2:
        return vals_arr[:, :, 1]
    elif vals_arr.ndim == 3 and vals_arr.shape[0] == 2:
        return vals_arr[1, :, :]
    elif vals_arr.ndim == 2:
        return vals_arr
    else:
        raise ValueError(f"Unexpected SHAP values shape: {vals_arr.shape}")


def extract_base_value(explainer: shap.TreeExplainer) -> float:
    """Extract scalar expected base value for class 1."""
    ev = explainer.expected_value
    if isinstance(ev, (list, np.ndarray)):
        if len(ev) >= 2:
            return float(ev[1])
        return float(ev[0])
    return float(ev)


def compute_shap_analysis(
    model: Any,
    X_sample: pd.DataFrame,
    model_name: str = "Model"
) -> Tuple[shap.TreeExplainer, np.ndarray, float]:
    """Create TreeExplainer and compute positive-class SHAP values."""
    explainer = shap.TreeExplainer(model)
    raw_shap = explainer.shap_values(X_sample)
    shap_vals = extract_positive_class_shap_values(raw_shap)
    base_val = extract_base_value(explainer)
    return explainer, shap_vals, base_val


def plot_shap_summary(
    shap_values: np.ndarray,
    X_sample: pd.DataFrame,
    model_name: str,
    output_path: Path
) -> None:
    """SHAP Beeswarm summary plot."""
    plt.figure(figsize=(10, 7), dpi=300)
    shap.summary_plot(
        shap_values,
        X_sample,
        plot_type="dot",
        show=False,
        max_display=15
    )
    plt.title(f"{model_name} - SHAP Summary Beeswarm Plot (Impact on Diabetes=1)", 
              fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("SHAP Value (Impact on Log-Odds of Diabetes)", fontsize=11)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_shap_feature_importance_bar(
    shap_values: np.ndarray,
    feature_names: List[str],
    model_name: str,
    output_path: Path
) -> pd.DataFrame:
    """SHAP Global Feature Importance (mean absolute SHAP value)."""
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    imp_df = pd.DataFrame({
        "Feature": feature_names,
        "Mean_Absolute_SHAP": mean_abs_shap
    }).sort_values(by="Mean_Absolute_SHAP", ascending=True)
    
    color_map = {
        "LightGBM": "#2b5c8f",
        "CatBoost": "#d95f02",
        "XGBoost": "#238b45"
    }
    bar_color = color_map.get(model_name, "#2b5c8f")
    for key, c in color_map.items():
        if key in model_name:
            bar_color = c
            break
            
    plt.figure(figsize=(9, 6), dpi=300)
    plt.barh(imp_df["Feature"], imp_df["Mean_Absolute_SHAP"], color=bar_color)
    plt.title(f"{model_name} - Global Feature Importance (Mean |SHAP|)", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Mean |SHAP Value| (Average Impact Magnitude)", fontsize=11)
    
    for idx, (val, feat) in enumerate(zip(imp_df["Mean_Absolute_SHAP"], imp_df["Feature"])):
        plt.text(val + (imp_df["Mean_Absolute_SHAP"].max() * 0.01), idx, f"{val:.4f}", 
                 va="center", fontsize=9, fontweight="bold")
                 
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    
    return imp_df.sort_values(by="Mean_Absolute_SHAP", ascending=False)


def plot_shap_waterfall_single(
    explainer: shap.TreeExplainer,
    shap_values: np.ndarray,
    base_val: float,
    X_sample: pd.DataFrame,
    sample_idx: int,
    model_name: str,
    output_path: Path
) -> None:
    """Generate SHAP waterfall plot for an individual patient instance."""
    exp_instance = shap.Explanation(
        values=shap_values[sample_idx],
        base_values=base_val,
        data=X_sample.iloc[sample_idx].values,
        feature_names=list(X_sample.columns)
    )
    
    plt.figure(figsize=(9, 6), dpi=300)
    shap.plots.waterfall(exp_instance, show=False, max_display=10)
    plt.title(f"{model_name} - Local Explanation Waterfall (Sample #{sample_idx})", 
              fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def aggregate_encoded_shap_to_original_features(
    shap_values: np.ndarray,
    feature_names: List[str]
) -> Dict[str, float]:
    """Aggregate One-Hot Encoded features back to original 8 features.
    Computes mean(|SHAP|) per column, then sums over dummy categories.
    Works identically for LightGBM and XGBoost encoded feature matrices.
    """
    mean_abs_per_col = np.mean(np.abs(shap_values), axis=0)
    col_to_shap = dict(zip(feature_names, mean_abs_per_col))
    
    aggregated: Dict[str, float] = {feat: 0.0 for feat in NUMERICAL_FEATURES + CATEGORICAL_FEATURES}
    
    for feat_name, shap_val in col_to_shap.items():
        matched = False
        for cat in CATEGORICAL_FEATURES:
            if feat_name.startswith(f"{cat}_") or feat_name == cat:
                aggregated[cat] += float(shap_val)
                matched = True
                break
        if not matched:
            if feat_name in aggregated:
                aggregated[feat_name] += float(shap_val)
                
    return aggregated


# Backward compatibility alias
def aggregate_lightgbm_shap_to_original_features(
    lgbm_shap_values: np.ndarray,
    lgbm_feature_names: List[str]
) -> Dict[str, float]:
    return aggregate_encoded_shap_to_original_features(lgbm_shap_values, lgbm_feature_names)


def plot_shap_comparison(
    lgbm_agg_shap: Dict[str, float],
    cb_agg_shap: Dict[str, float],
    xgb_agg_shap: Dict[str, float] = None,
    output_dir: Path = FIGURES_DIR
) -> pd.DataFrame:
    """Grouped bar chart comparing aggregated global feature importance across 3 models."""
    features = list(lgbm_agg_shap.keys())
    lgbm_vals = [lgbm_agg_shap[f] for f in features]
    cb_vals = [cb_agg_shap[f] for f in features]
    
    data_dict = {
        "Feature": features,
        "LightGBM_Mean_Abs_SHAP": lgbm_vals,
        "CatBoost_Mean_Abs_SHAP": cb_vals
    }
    
    if xgb_agg_shap is not None:
        xgb_vals = [xgb_agg_shap[f] for f in features]
        data_dict["XGBoost_Mean_Abs_SHAP"] = xgb_vals
        comp_df = pd.DataFrame(data_dict)
        comp_df["Average_Importance"] = (
            comp_df["LightGBM_Mean_Abs_SHAP"] + 
            comp_df["CatBoost_Mean_Abs_SHAP"] + 
            comp_df["XGBoost_Mean_Abs_SHAP"]
        ) / 3.0
    else:
        comp_df = pd.DataFrame(data_dict)
        comp_df["Average_Importance"] = (comp_df["LightGBM_Mean_Abs_SHAP"] + comp_df["CatBoost_Mean_Abs_SHAP"]) / 2.0
        
    comp_df = comp_df.sort_values(by="Average_Importance", ascending=False).reset_index(drop=True)
    
    plt.figure(figsize=(12, 6.5), dpi=300)
    x = np.arange(len(comp_df))
    
    if xgb_agg_shap is not None:
        width = 0.25
        plt.bar(x - width, comp_df["LightGBM_Mean_Abs_SHAP"], width, label="LightGBM", color="#1f77b4")
        plt.bar(x, comp_df["CatBoost_Mean_Abs_SHAP"], width, label="CatBoost", color="#ff7f0e")
        plt.bar(x + width, comp_df["XGBoost_Mean_Abs_SHAP"], width, label="XGBoost", color="#2ca02c")
        
        for i in x:
            lgbm_h = comp_df["LightGBM_Mean_Abs_SHAP"].iloc[i]
            cb_h = comp_df["CatBoost_Mean_Abs_SHAP"].iloc[i]
            xgb_h = comp_df["XGBoost_Mean_Abs_SHAP"].iloc[i]
            plt.text(i - width, lgbm_h + 0.02, f"{lgbm_h:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
            plt.text(i, cb_h + 0.02, f"{cb_h:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
            plt.text(i + width, xgb_h + 0.02, f"{xgb_h:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    else:
        width = 0.35
        plt.bar(x - width/2, comp_df["LightGBM_Mean_Abs_SHAP"], width, label="LightGBM", color="#1f77b4")
        plt.bar(x + width/2, comp_df["CatBoost_Mean_Abs_SHAP"], width, label="CatBoost", color="#ff7f0e")
        for i in x:
            lgbm_h = comp_df["LightGBM_Mean_Abs_SHAP"].iloc[i]
            cb_h = comp_df["CatBoost_Mean_Abs_SHAP"].iloc[i]
            plt.text(i - width/2, lgbm_h + 0.02, f"{lgbm_h:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
            plt.text(i + width/2, cb_h + 0.02, f"{cb_h:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
            
    plt.xlabel("Original Clinical Variables", fontsize=11, fontweight="bold")
    plt.ylabel("Mean |SHAP Value|", fontsize=11, fontweight="bold")
    plt.title("Cross-Model Global Feature Importance Comparison (SHAP: 3 Algorithms)", fontsize=13, fontweight="bold", pad=15)
    plt.xticks(x, comp_df["Feature"], rotation=20, ha="right", fontsize=10)
    plt.legend(frameon=True, fontsize=11)
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(output_dir / "17_shap_feature_importance_comparison.png", dpi=300)
    plt.close()
    
    return comp_df
