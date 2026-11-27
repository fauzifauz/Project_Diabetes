"""Data Preprocessing and Splitting module.
Strictly prevents data leakage by fitting all transformers solely on training data.
"""
from typing import Tuple, List, Dict, Any
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from config.config import (
    TARGET_COLUMN,
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    TEST_SIZE,
    VAL_SIZE_OF_TRAIN_VAL,
    RANDOM_STATE
)


def split_data(
    df: pd.DataFrame, 
    target_col: str = TARGET_COLUMN,
    random_state: int = RANDOM_STATE
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Split dataset into 64% Training, 16% Validation, and 20% Testing sets with stratification.
    
    Args:
        df: Full dataframe.
        target_col: Target column name.
        random_state: Seed for reproducibility.
        
    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Split 1: 80% (Train+Val), 20% Test
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=random_state, stratify=y
    )
    
    # Split 2: From 80%, split 80% Train (0.8 * 0.8 = 0.64) and 20% Val (0.8 * 0.2 = 0.16)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=VAL_SIZE_OF_TRAIN_VAL, random_state=random_state, stratify=y_train_val
    )
    
    return X_train, X_val, X_test, y_train, y_val, y_test


def get_split_summary(
    y_train: pd.Series, 
    y_val: pd.Series, 
    y_test: pd.Series
) -> Dict[str, Dict[str, Any]]:
    """Generate summary of sample counts and class distributions across splits."""
    total = len(y_train) + len(y_val) + len(y_test)
    
    def summarize(y_subset: pd.Series, name: str) -> Dict[str, Any]:
        counts = y_subset.value_counts().to_dict()
        pcts = (y_subset.value_counts(normalize=True) * 100).round(2).to_dict()
        return {
            "subset": name,
            "count": len(y_subset),
            "percentage_of_total": round(len(y_subset) / total * 100, 2),
            "class_0_count": counts.get(0, 0),
            "class_1_count": counts.get(1, 0),
            "class_0_pct": pcts.get(0, 0.0),
            "class_1_pct": pcts.get(1, 0.0),
            "imbalance_ratio": round(counts.get(0, 0) / max(1, counts.get(1, 0)), 2)
        }
        
    return {
        "train": summarize(y_train, "Training"),
        "val": summarize(y_val, "Validation"),
        "test": summarize(y_test, "Testing")
    }


def build_lightgbm_preprocessor() -> ColumnTransformer:
    """Build scikit-learn ColumnTransformer for LightGBM.
    
    - Categorical: Most Frequent SimpleImputer + OneHotEncoder(handle_unknown='ignore')
    - Numerical: Median SimpleImputer
    """
    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, NUMERICAL_FEATURES),
            ("cat", cat_pipeline, CATEGORICAL_FEATURES)
        ],
        remainder="drop"
    )
    return preprocessor


def preprocess_for_lightgbm(
    X_train: pd.DataFrame, 
    X_val: pd.DataFrame, 
    X_test: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, ColumnTransformer, List[str]]:
    """Fit preprocessor solely on X_train and transform X_train, X_val, X_test for LightGBM.
    
    Returns:
        X_train_proc, X_val_proc, X_test_proc, preprocessor, feature_names
    """
    preprocessor = build_lightgbm_preprocessor()
    
    # Fit only on train
    preprocessor.fit(X_train)
    
    # Transform
    X_train_trans = preprocessor.transform(X_train)
    X_val_trans = preprocessor.transform(X_val)
    X_test_trans = preprocessor.transform(X_test)
    
    # Extract feature names
    cat_feature_names = list(preprocessor.named_transformers_["cat"].named_steps["ohe"].get_feature_names_out(CATEGORICAL_FEATURES))
    feature_names = NUMERICAL_FEATURES + cat_feature_names
    
    # Wrap back to DataFrame for readability and SHAP compatibility
    X_train_df = pd.DataFrame(X_train_trans, columns=feature_names, index=X_train.index)
    X_val_df = pd.DataFrame(X_val_trans, columns=feature_names, index=X_val.index)
    X_test_df = pd.DataFrame(X_test_trans, columns=feature_names, index=X_test.index)
    
    return X_train_df, X_val_df, X_test_df, preprocessor, feature_names


class CatBoostDataPreprocessor:
    """Custom preprocessor for CatBoost preserving native categorical formats.
    Imputes missing values using statistics fitted strictly on training data.
    """
    def __init__(self, cat_features: List[str] = CATEGORICAL_FEATURES, num_features: List[str] = NUMERICAL_FEATURES):
        self.cat_features = cat_features
        self.num_features = num_features
        self.num_medians_: Dict[str, float] = {}
        self.cat_modes_: Dict[str, str] = {}
        
    def fit(self, X: pd.DataFrame) -> "CatBoostDataPreprocessor":
        for col in self.num_features:
            self.num_medians_[col] = float(X[col].median())
        for col in self.cat_features:
            mode_val = X[col].mode().dropna()
            self.cat_modes_[col] = str(mode_val.iloc[0]) if not mode_val.empty else "Missing"
        return self
        
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_out = X.copy()
        for col in self.num_features:
            if col in X_out.columns:
                X_out[col] = X_out[col].fillna(self.num_medians_[col]).astype(float)
        for col in self.cat_features:
            if col in X_out.columns:
                X_out[col] = X_out[col].fillna(self.cat_modes_[col]).astype(str)
        return X_out


def preprocess_for_catboost(
    X_train: pd.DataFrame, 
    X_val: pd.DataFrame, 
    X_test: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, CatBoostDataPreprocessor, List[str]]:
    """Impute missing values using training statistics and retain categorical features as strings."""
    preprocessor = CatBoostDataPreprocessor(
        cat_features=CATEGORICAL_FEATURES, 
        num_features=NUMERICAL_FEATURES
    )
    preprocessor.fit(X_train)
    
    X_train_proc = preprocessor.transform(X_train)
    X_val_proc = preprocessor.transform(X_val)
    X_test_proc = preprocessor.transform(X_test)
    
    return X_train_proc, X_val_proc, X_test_proc, preprocessor, CATEGORICAL_FEATURES
