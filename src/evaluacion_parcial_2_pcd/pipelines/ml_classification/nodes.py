"""Nodos para modelos de clasificación"""
from typing import Dict, Any
import numpy as np
import pandas as pd
from evaluacion_parcial_2_pcd.data_preprocessing import prepare_classification_data
from evaluacion_parcial_2_pcd.model_training import (
    train_classification_models, create_classification_pipelines, get_best_model
)


def prepare_classification_datasets(cleaned_data: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """Prepara datos para clasificación"""
    consultas = cleaned_data['consultas']
    examenes = cleaned_data['examenes']
    medicamentos = cleaned_data['medicamentos']
    
    X_scaled, y, columns = prepare_classification_data(consultas, examenes, medicamentos)
    
    return {
        'X': X_scaled,
        'y': y,
        'feature_names': columns
    }


def train_classification_bundle(classification_data: Dict[str, Any]) -> Dict[str, Any]:
    """Entrena múltiples modelos de clasificación"""
    X = classification_data['X']
    y = classification_data['y']
    
    # Debugging
    print(f"\n[DEBUG] X shape: {X.shape}, dtype: {X.dtype}")
    print(f"[DEBUG] y shape: {y.shape}, dtype: {y.dtype}")
    print(f"[DEBUG] y sample: {y[:5]}")
    
    # Detectar NaN en y (usar pd.isna para StringArray)
    y_nan_mask = pd.isna(y)
    nan_count = y_nan_mask.sum()
    print(f"[DEBUG] y NaN count: {nan_count}")
    
    # Asegurar que no haya NaN en X
    if isinstance(X, np.ndarray) and np.isnan(X).sum() > 0:
        print(f"[WARNING] X tiene NaN, aplicando nan_to_num")
        X = np.nan_to_num(X, nan=0.0)
    
    # Eliminar filas con NaN en y
    if nan_count > 0:
        print(f"[WARNING] y tiene {nan_count} NaN, eliminando...")
        X = X[~y_nan_mask]
        y = y[~y_nan_mask]
        print(f"[WARNING] Después de eliminar NaN: X shape {X.shape}, y shape {y.shape}")
    
    # Convertir X a numpy array si no lo es
    if not isinstance(X, np.ndarray):
        X = np.asarray(X)
    
    # Convertir y a numpy array de strings (elimina StringArray)
    y = np.asarray(y, dtype=str)
    
    results = train_classification_models(X, y, test_size=0.2, random_state=42)
    
    # Obtener mejor modelo
    best_name, best_pipeline = get_best_model(results, metric='f1_score')
    
    return {
        'all_results': results,
        'best_model_name': best_name,
        'best_model': best_pipeline,
        'best_f1_score': results[best_name]['f1_score']
    }
