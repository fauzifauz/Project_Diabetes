"""Data loader and Exploratory Data Analysis (EDA) module.
"""
from pathlib import Path
from typing import Dict, Tuple, Any
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def load_raw_data(filepath: Path) -> pd.DataFrame:
    """Load raw dataset from CSV file.
    
    Args:
        filepath: Path to the CSV dataset.
        
    Returns:
        pd.DataFrame: Loaded dataset.
    """
    if not filepath.exists():
        raise FileNotFoundError(f"Dataset not found at: {filepath}")
    df = pd.read_csv(filepath)
    return df


def get_dataset_info(df: pd.DataFrame) -> Dict[str, Any]:
    """Extract structural and descriptive metadata from dataset.
    
    Args:
        df: Pandas DataFrame.
        
    Returns:
        Dict containing dataset metadata.
    """
    missing_series = df.isnull().sum()
    duplicate_count = int(df.duplicated().sum())
    
    info = {
        "num_rows": len(df),
        "num_cols": len(df.columns),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": missing_series[missing_series > 0].to_dict(),
        "total_missing": int(missing_series.sum()),
        "duplicate_count": duplicate_count,
        "duplicate_pct": round(duplicate_count / len(df) * 100, 2),
        "target_distribution": df["diabetes"].value_counts().to_dict(),
        "target_percentage": (df["diabetes"].value_counts(normalize=True) * 100).round(2).to_dict(),
        "unique_values_per_col": {col: int(df[col].nunique()) for col in df.columns}
    }
    return info


def generate_eda_figures(df: pd.DataFrame, output_dir: Path) -> None:
    """Generate high-resolution EDA visualisations.
    
    Args:
        df: Input DataFrame.
        output_dir: Directory to save figure plots.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", font="sans-serif")
    
    # 1. Target Distribution Bar Chart
    plt.figure(figsize=(7, 5), dpi=300)
    target_counts = df["diabetes"].value_counts().rename(index={0: "Non-Diabetic (0)", 1: "Diabetic (1)"})
    palette = ["#2b5c8f", "#d95f02"]
    ax = sns.barplot(x=target_counts.index, y=target_counts.values, hue=target_counts.index, palette=palette, legend=False)
    plt.title("Distribution of Target Variable (Diabetes)", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Diabetes Status", fontsize=11)
    plt.ylabel("Sample Count", fontsize=11)
    total = len(df)
    for p in ax.patches:
        count = int(p.get_height())
        pct = (count / total) * 100
        ax.annotate(f"{count:,}\n({pct:.2f}%)", 
                    (p.get_x() + p.get_width() / 2., p.get_height() / 2),
                    ha="center", va="center", color="white", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "01_target_distribution.png", dpi=300)
    plt.close()

    # 2. Histograms of Numerical Features
    num_cols = ["age", "bmi", "HbA1c_level", "blood_glucose_level"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), dpi=300)
    axes = axes.flatten()
    for i, col in enumerate(num_cols):
        sns.histplot(data=df, x=col, hue="diabetes", kde=True, ax=axes[i], 
                     palette={0: "#2b5c8f", 1: "#d95f02"}, element="step", stat="density", common_norm=False)
        axes[i].set_title(f"Distribution of {col}", fontsize=11, fontweight="bold")
        axes[i].set_xlabel(col, fontsize=10)
        axes[i].set_ylabel("Density", fontsize=10)
    plt.suptitle("Histograms of Continuous Numerical Features by Class", fontsize=14, fontweight="bold", y=1.00)
    plt.tight_layout()
    plt.savefig(output_dir / "02_numerical_histograms.png", dpi=300)
    plt.close()

    # 3. Boxplots for Outlier Detection
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=300)
    axes = axes.flatten()
    for i, col in enumerate(num_cols):
        sns.boxplot(data=df, x="diabetes", y=col, ax=axes[i], 
                    hue="diabetes", palette={0: "#2b5c8f", 1: "#d95f02"}, legend=False)
        axes[i].set_title(f"Boxplot of {col} by Diabetes Class", fontsize=11, fontweight="bold")
        axes[i].set_xticklabels(["Non-Diabetic (0)", "Diabetic (1)"])
        axes[i].set_xlabel("Class", fontsize=10)
        axes[i].set_ylabel(col, fontsize=10)
    plt.suptitle("Boxplots for Numerical Features Outlier Detection", fontsize=14, fontweight="bold", y=1.00)
    plt.tight_layout()
    plt.savefig(output_dir / "03_numerical_boxplots.png", dpi=300)
    plt.close()

    # 4. Countplots for Categorical and Binary Features
    cat_cols = ["gender", "smoking_history", "hypertension", "heart_disease"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=300)
    axes = axes.flatten()
    for i, col in enumerate(cat_cols):
        sns.countplot(data=df, x=col, hue="diabetes", ax=axes[i], 
                      palette={0: "#2b5c8f", 1: "#d95f02"})
        axes[i].set_title(f"Countplot of {col} by Class", fontsize=11, fontweight="bold")
        axes[i].set_xlabel(col, fontsize=10)
        axes[i].set_ylabel("Count", fontsize=10)
        if df[col].nunique() > 3:
            axes[i].tick_params(axis="x", rotation=25)
    plt.suptitle("Categorical & Binary Features Distribution by Class", fontsize=14, fontweight="bold", y=1.00)
    plt.tight_layout()
    plt.savefig(output_dir / "04_categorical_countplots.png", dpi=300)
    plt.close()

    # 5. Correlation Heatmap (using numerical & encoded binary variables)
    numeric_df = df.copy()
    # Map gender if simple binary, else keep numeric columns + target
    num_vars = ["age", "hypertension", "heart_disease", "bmi", "HbA1c_level", "blood_glucose_level", "diabetes"]
    corr_matrix = numeric_df[num_vars].corr(method="spearman")
    
    plt.figure(figsize=(9, 7), dpi=300)
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    sns.heatmap(corr_matrix, mask=mask, cmap=cmap, vmin=-1.0, vmax=1.0, center=0,
                annot=True, fmt=".2f", square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
    plt.title("Spearman Correlation Heatmap (Numerical & Clinical Features)", fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(output_dir / "05_correlation_heatmap.png", dpi=300)
    plt.close()
