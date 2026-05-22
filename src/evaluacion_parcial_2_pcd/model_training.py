"""
Módulo de Entrenamiento de Modelos

Define y entrena múltiples modelos de clasificación y regresión con sklearn Pipelines.
Evita data leakage usando pipelines integrados.
"""

from typing import Dict, Tuple, Any
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier
from sklearn.svm import SVC, SVR
from sklearn.metrics import f1_score, r2_score, accuracy_score, mean_squared_error, mean_absolute_error


def create_classification_pipelines() -> Dict[str, Pipeline]:
    """
    Crea múltiples pipelines de clasificación con sklearn Pipeline.
    
    Returns:
        Diccionario de nombre -> Pipeline
    """
    pipelines = {
        'Logistic Regression': Pipeline([
            ('scaler', StandardScaler()),
            ('model', LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced'))
        ]),
        'Random Forest': Pipeline([
            ('scaler', StandardScaler()),
            ('model', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, class_weight='balanced'))
        ]),
        'Gradient Boosting': Pipeline([
            ('scaler', StandardScaler()),
            ('model', GradientBoostingClassifier(n_estimators=100, random_state=42))
        ]),
        'SVM': Pipeline([
            ('scaler', StandardScaler()),
            ('model', SVC(kernel='rbf', random_state=42, class_weight='balanced'))
        ])
    }
    return pipelines


def create_regression_pipelines() -> Dict[str, Pipeline]:
    """
    Crea múltiples pipelines de regresión con sklearn Pipeline.
    
    Returns:
        Diccionario de nombre -> Pipeline
    """
    pipelines = {
        'Linear Regression': Pipeline([
            ('scaler', StandardScaler()),
            ('model', LinearRegression())
        ]),
        'Random Forest': Pipeline([
            ('scaler', StandardScaler()),
            ('model', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
        ]),
        'SVR': Pipeline([
            ('scaler', StandardScaler()),
            ('model', SVR(kernel='rbf'))
        ])
    }
    return pipelines


def train_classification_models(X: np.ndarray, y: np.ndarray, 
                                test_size: float = 0.2,
                                random_state: int = 42) -> Dict[str, Dict[str, Any]]:
    """
    Entrena múltiples modelos de clasificación y evalúa.
    
    Args:
        X: Features (ya escalado en preparación)
        y: Target
        test_size: Proporción de test
        random_state: Para reproducibilidad
        
    Returns:
        Diccionario con resultados de cada modelo
    """
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    pipelines = create_classification_pipelines()
    results = {}
    
    for name, pipeline in pipelines.items():
        # Entrenar (el pipeline maneja el escalado)
        pipeline.fit(X_train, y_train)
        
        # Predecir
        y_pred = pipeline.predict(X_test)
        
        # Evaluar
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        accuracy = accuracy_score(y_test, y_pred)
        
        results[name] = {
            'pipeline': pipeline,
            'f1_score': f1,
            'accuracy': accuracy,
            'y_pred': y_pred,
            'estado': 'APROBADO' if f1 >= 0.85 else 'NO APROBADO'
        }
    
    return results


def train_regression_models(X: np.ndarray, y: np.ndarray,
                            test_size: float = 0.2,
                            random_state: int = 42) -> Dict[str, Dict[str, Any]]:
    """
    Entrena múltiples modelos de regresión y evalúa.
    
    Args:
        X: Features (ya escalado)
        y: Target
        test_size: Proporción de test
        random_state: Para reproducibilidad
        
    Returns:
        Diccionario con resultados de cada modelo
    """
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    pipelines = create_regression_pipelines()
    results = {}
    
    for name, pipeline in pipelines.items():
        try:
            # Entrenar
            pipeline.fit(X_train, y_train)
            
            # Predecir
            y_pred = pipeline.predict(X_test)
            
            # Evaluar
            r2 = r2_score(y_test, y_pred)
            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            
            results[name] = {
                'pipeline': pipeline,
                'r2_score': r2,
                'mae': mae,
                'rmse': rmse,
                'y_pred': y_pred,
                'estado': 'APROBADO' if r2 >= 0.85 else 'NO APROBADO'
            }
        except Exception as e:
            results[name] = {'error': str(e)}
    
    return results


def get_best_model(results: Dict[str, Dict[str, Any]], 
                   metric: str = 'f1_score') -> Tuple[str, Pipeline]:
    """
    Retorna el mejor modelo según una métrica.
    
    Args:
        results: Diccionario de resultados
        metric: Métrica a optimizar ('f1_score', 'r2_score', etc.)
        
    Returns:
        Tupla (nombre_modelo, pipeline)
    """
    best_name = max(
        (name for name, res in results.items() if metric in res),
        key=lambda x: results[x][metric]
    )
    return best_name, results[best_name]['pipeline']
