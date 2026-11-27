"""CatBoost Training and Threshold Optimization module.
Uses native categorical feature processing and auto_class_weights='Balanced'.
"""
from typing import Dict, Any, Tuple, List
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import precision_recall_curve
import joblib

from config.config import CATBOOST_CONFIG, MODEL_PATHS, CATEGORICAL_FEATURES


def find_optimal_threshold(y_true: pd.Series, y_probs: np.ndarray) -> Tuple[float, float]:
    """Determine probability threshold that maximizes F1-Score on validation set.
    
    Args:
        y_true: Ground truth binary labels.
        y_probs: Predicted probabilities for positive class (diabetes=1).
        
    Returns:
        Tuple[float, float]: (best_threshold, best_f1)
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)
    f1_scores = np.where(
        (precisions[:-1] + recalls[:-1]) > 0,
        2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1]),
        0.0
    )
    best_idx = np.argmax(f1_scores)
    best_threshold = float(thresholds[best_idx])
    best_f1 = float(f1_scores[best_idx])
    return best_threshold, best_f1


def train_catboost_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    cat_features: List[str] = CATEGORICAL_FEATURES,
    custom_params: Dict[str, Any] = None,
    early_stopping_rounds: int = 50
) -> Tuple[CatBoostClassifier, Dict[str, Any]]:
    """Train CatBoost model with native categorical processing and early stopping.
    
    Returns:
        Tuple[CatBoostClassifier, Dict[str, Any]]: Trained model and training info dictionary.
    """
    params = CATBOOST_CONFIG.copy()
    if custom_params:
        params.update(custom_params)
        
    params["early_stopping_rounds"] = early_stopping_rounds
    
    # Filter cat_features that exist in X_train (for experiment B where features may differ)
    active_cat_features = [col for col in cat_features if col in X_train.columns]
    
    train_pool = Pool(X_train, y_train, cat_features=active_cat_features)
    val_pool = Pool(X_val, y_val, cat_features=active_cat_features)
    
    model = CatBoostClassifier(**params)
    model.fit(
        train_pool,
        eval_set=val_pool,
        use_best_model=True,
        verbose=False
    )
    
    # Threshold optimization on validation data
    val_probs = model.predict_proba(val_pool)[:, 1]
    best_threshold, best_val_f1 = find_optimal_threshold(y_val, val_probs)
    
    best_iteration = model.get_best_iteration()
    
    info = {
        "algorithm": "CatBoost",
        "auto_class_weights": params.get("auto_class_weights", "Balanced"),
        "best_iteration": int(best_iteration) if best_iteration is not None else None,
        "optimal_threshold": round(best_threshold, 4),
        "val_f1_at_optimal_threshold": round(best_val_f1, 4),
        "hyperparameters": params
    }
    
    return model, info


def save_catboost_artifacts(model: CatBoostClassifier, filepath: str = None) -> None:
    """Serialize CatBoost model to native .cbm format and joblib format for compatibility."""
    cbm_path = MODEL_PATHS["catboost_model"]
    model.save_model(str(cbm_path))
    # Also save as pkl for unified loading if needed
    joblib.dump(model, str(cbm_path).replace(".cbm", ".pkl"))
