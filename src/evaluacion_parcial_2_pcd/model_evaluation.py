"""
Módulo de Evaluación de Modelos

Funciones para evaluación con validación cruzada y múltiples métricas.
"""

from typing import Dict, Tuple, Any
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_validate, StratifiedKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    f1_score, accuracy_score, precision_score, recall_score,
    mean_squared_error, r2_score, mean_absolute_error
)


def evaluate_classification_with_cv(pipeline: Pipeline,
                                     X: np.ndarray,
                                     y: np.ndarray,
                                     cv: int = 5,
                                     random_state: int = 42) -> Dict[str, Any]:
    """
    Evalúa un modelo de clasificación con validación cruzada (5-Fold).
    
    Args:
        pipeline: sklearn Pipeline de clasificación
        X: Features
        y: Target
        cv: Número de folds
        random_state: Para reproducibilidad
        
    Returns:
        Diccionario con resultados de CV
    """
    # Validar que X no contenga NaN (y puede ser strings)
    if isinstance(X, np.ndarray) and np.isnan(X).any():
        raise ValueError("X contiene valores NaN. Limpia los datos antes de evaluar.")
    
    cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    
    scoring = {
        'accuracy': 'accuracy',
        'f1_weighted': 'f1_weighted',
        'precision_weighted': 'precision_weighted',
        'recall_weighted': 'recall_weighted'
    }
    
    cv_results = cross_validate(
        pipeline, X, y, cv=cv_splitter,
        scoring=scoring, return_train_score=True
    )
    
    return cv_results


def evaluate_regression_with_cv(pipeline: Pipeline,
                                 X: np.ndarray,
                                 y: np.ndarray,
                                 cv: int = 5,
                                 random_state: int = 42) -> Dict[str, Any]:
    """
    Evalúa un modelo de regresión con validación cruzada (5-Fold).
    
    Args:
        pipeline: sklearn Pipeline de regresión
        X: Features
        y: Target
        cv: Número de folds
        random_state: Para reproducibilidad
        
    Returns:
        Diccionario con resultados de CV
    """
    # Validar que X no contenga NaN (y contiene números)
    if isinstance(X, np.ndarray) and np.isnan(X).any():
        raise ValueError("X contiene valores NaN. Limpia los datos antes de evaluar.")
    
    cv_splitter = KFold(n_splits=cv, shuffle=True, random_state=random_state)
    
    scoring = {
        'r2': 'r2',
        'neg_mean_squared_error': 'neg_mean_squared_error',
        'neg_mean_absolute_error': 'neg_mean_absolute_error'
    }
    
    cv_results = cross_validate(
        pipeline, X, y, cv=cv_splitter,
        scoring=scoring, return_train_score=True
    )
    
    return cv_results


def summarize_classification_cv(cv_results: Dict[str, np.ndarray],
                                 model_name: str) -> pd.DataFrame:
    """
    Resume resultados de CV para clasificación.
    
    Args:
        cv_results: Salida de cross_validate
        model_name: Nombre del modelo
        
    Returns:
        DataFrame con resumen
    """
    summary = {
        'Modelo': model_name,
        'Accuracy (Test)': f"{cv_results['test_accuracy'].mean():.4f} (±{cv_results['test_accuracy'].std():.4f})",
        'F1-Score (Test)': f"{cv_results['test_f1_weighted'].mean():.4f} (±{cv_results['test_f1_weighted'].std():.4f})",
        'Precision (Test)': f"{cv_results['test_precision_weighted'].mean():.4f} (±{cv_results['test_precision_weighted'].std():.4f})",
        'Recall (Test)': f"{cv_results['test_recall_weighted'].mean():.4f} (±{cv_results['test_recall_weighted'].std():.4f})"
    }
    
    return pd.DataFrame([summary])


def summarize_regression_cv(cv_results: Dict[str, np.ndarray],
                             model_name: str) -> pd.DataFrame:
    """
    Resume resultados de CV para regresión.
    
    Args:
        cv_results: Salida de cross_validate
        model_name: Nombre del modelo
        
    Returns:
        DataFrame con resumen
    """
    r2_test = cv_results['test_r2']
    rmse_test = np.sqrt(-cv_results['test_neg_mean_squared_error'])
    mae_test = -cv_results['test_neg_mean_absolute_error']
    
    summary = {
        'Modelo': model_name,
        'R² (Test)': f"{r2_test.mean():.4f} (±{r2_test.std():.4f})",
        'RMSE (Test)': f"{rmse_test.mean():.2f} (±{rmse_test.std():.2f})",
        'MAE (Test)': f"{mae_test.mean():.2f} (±{mae_test.std():.2f})"
    }
    
    return pd.DataFrame([summary])


def compare_models_classification(models_dict: Dict[str, Pipeline],
                                   X: np.ndarray,
                                   y: np.ndarray,
                                   cv: int = 5) -> pd.DataFrame:
    """
    Compara múltiples modelos de clasificación con CV.
    
    Args:
        models_dict: Diccionario de pipelines
        X: Features
        y: Target
        cv: Número de folds
        
    Returns:
        DataFrame con comparativa
    """
    results = []
    for name, pipeline in models_dict.items():
        cv_results = evaluate_classification_with_cv(pipeline, X, y, cv)
        summary = summarize_classification_cv(cv_results, name)
        results.append(summary)
    
    return pd.concat(results, ignore_index=True)


def compare_models_regression(models_dict: Dict[str, Pipeline],
                               X: np.ndarray,
                               y: np.ndarray,
                               cv: int = 5) -> pd.DataFrame:
    """
    Compara múltiples modelos de regresión con CV.
    
    Args:
        models_dict: Diccionario de pipelines
        X: Features
        y: Target
        cv: Número de folds
        
    Returns:
        DataFrame con comparativa
    """
    results = []
    for name, pipeline in models_dict.items():
        cv_results = evaluate_regression_with_cv(pipeline, X, y, cv)
        summary = summarize_regression_cv(cv_results, name)
        results.append(summary)
    
    return pd.concat(results, ignore_index=True)
