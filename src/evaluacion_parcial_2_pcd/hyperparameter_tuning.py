"""
Módulo de Optimización de Hiperparámetros

Funciones para GridSearchCV y RandomizedSearchCV con análisis de impacto.
"""

from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, KFold
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC, SVR
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import time


def grid_search_rf_classification(X: np.ndarray, 
                                   y: np.ndarray,
                                   cv: int = 5,
                                   random_state: int = 42) -> Dict[str, Any]:
    """
    Optimiza hiperparámetros de Random Forest para clasificación con GridSearchCV.
    
    Args:
        X: Features
        y: Target
        cv: Número de folds
        random_state: Para reproducibilidad
        
    Returns:
        Diccionario con resultados y mejor modelo
    """
    param_grid = {
        'model__n_estimators': [50, 100, 200],
        'model__max_depth': [10, 20, None],
        'model__min_samples_split': [2, 5, 10],
        'model__min_samples_leaf': [1, 2, 4],
        'model__max_features': ['sqrt', 'log2']
    }
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model', RandomForestClassifier(random_state=random_state, n_jobs=-1))
    ])
    
    cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    
    print("GridSearchCV - Random Forest Clasificación")
    print(f"Combinaciones totales: {np.prod([len(v) for v in param_grid.values()])}")
    
    start = time.time()
    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=cv_splitter,
        scoring='f1_weighted',
        n_jobs=-1,
        verbose=0
    )
    grid_search.fit(X, y)
    elapsed = time.time() - start
    
    return {
        'grid_search': grid_search,
        'best_params': grid_search.best_params_,
        'best_score': grid_search.best_score_,
        'time': elapsed,
        'cv_results': pd.DataFrame(grid_search.cv_results_)
    }


def grid_search_rf_regression(X: np.ndarray,
                               y: np.ndarray,
                               cv: int = 5,
                               random_state: int = 42) -> Dict[str, Any]:
    """
    Optimiza hiperparámetros de Random Forest para regresión con GridSearchCV.
    
    Args:
        X: Features
        y: Target
        cv: Número de folds
        random_state: Para reproducibilidad
        
    Returns:
        Diccionario con resultados y mejor modelo
    """
    param_grid = {
        'model__n_estimators': [50, 100, 200],
        'model__max_depth': [10, 20, None],
        'model__min_samples_split': [2, 5, 10],
        'model__min_samples_leaf': [1, 2, 4]
    }
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model', RandomForestRegressor(random_state=random_state, n_jobs=-1))
    ])
    
    cv_splitter = KFold(n_splits=cv, shuffle=True, random_state=random_state)
    
    print("GridSearchCV - Random Forest Regresión")
    print(f"Combinaciones totales: {np.prod([len(v) for v in param_grid.values()])}")
    
    start = time.time()
    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=cv_splitter,
        scoring='r2',
        n_jobs=-1,
        verbose=0
    )
    grid_search.fit(X, y)
    elapsed = time.time() - start
    
    return {
        'grid_search': grid_search,
        'best_params': grid_search.best_params_,
        'best_score': grid_search.best_score_,
        'time': elapsed,
        'cv_results': pd.DataFrame(grid_search.cv_results_)
    }


def random_search_svm_classification(X: np.ndarray,
                                      y: np.ndarray,
                                      cv: int = 5,
                                      random_state: int = 42,
                                      n_iter: int = 20) -> Dict[str, Any]:
    """
    Optimiza hiperparámetros de SVM para clasificación con RandomizedSearchCV.
    
    Args:
        X: Features
        y: Target
        cv: Número de folds
        random_state: Para reproducibilidad
        n_iter: Número de iteraciones
        
    Returns:
        Diccionario con resultados y mejor modelo
    """
    param_dist = {
        'model__C': np.logspace(-2, 2, 20),
        'model__gamma': np.logspace(-4, 1, 20),
        'model__kernel': ['rbf', 'poly', 'sigmoid']
    }
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model', SVC(random_state=random_state))
    ])
    
    cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    
    print(f"RandomizedSearchCV - SVM Clasificación ({n_iter} iteraciones)")
    
    start = time.time()
    random_search = RandomizedSearchCV(
        pipeline,
        param_dist,
        n_iter=n_iter,
        cv=cv_splitter,
        scoring='f1_weighted',
        n_jobs=-1,
        random_state=random_state,
        verbose=0
    )
    random_search.fit(X, y)
    elapsed = time.time() - start
    
    return {
        'random_search': random_search,
        'best_params': random_search.best_params_,
        'best_score': random_search.best_score_,
        'time': elapsed,
        'cv_results': pd.DataFrame(random_search.cv_results_)
    }


def random_search_svr_regression(X: np.ndarray,
                                  y: np.ndarray,
                                  cv: int = 5,
                                  random_state: int = 42,
                                  n_iter: int = 20) -> Dict[str, Any]:
    """
    Optimiza hiperparámetros de SVR para regresión con RandomizedSearchCV.
    
    Args:
        X: Features
        y: Target
        cv: Número de folds
        random_state: Para reproducibilidad
        n_iter: Número de iteraciones
        
    Returns:
        Diccionario con resultados y mejor modelo
    """
    param_dist = {
        'model__C': np.logspace(-1, 3, 20),
        'model__epsilon': np.logspace(-3, 0, 20),
        'model__gamma': np.logspace(-4, 1, 20),
        'model__kernel': ['rbf', 'poly', 'linear']
    }
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model', SVR())
    ])
    
    cv_splitter = KFold(n_splits=cv, shuffle=True, random_state=random_state)
    
    print(f"RandomizedSearchCV - SVR Regresión ({n_iter} iteraciones)")
    
    start = time.time()
    random_search = RandomizedSearchCV(
        pipeline,
        param_dist,
        n_iter=n_iter,
        cv=cv_splitter,
        scoring='r2',
        n_jobs=-1,
        random_state=random_state,
        verbose=0
    )
    random_search.fit(X, y)
    elapsed = time.time() - start
    
    return {
        'random_search': random_search,
        'best_params': random_search.best_params_,
        'best_score': random_search.best_score_,
        'time': elapsed,
        'cv_results': pd.DataFrame(random_search.cv_results_)
    }


def analyze_parameter_impact(cv_results: pd.DataFrame, 
                              param_name: str) -> pd.Series:
    """
    Analiza el impacto de un parámetro en el rendimiento.
    
    Args:
        cv_results: DataFrame de resultados CV
        param_name: Nombre del parámetro (sin 'param_' prefix)
        
    Returns:
        Series con promedio de score por valor del parámetro
    """
    full_param = f'param_{param_name}'
    if full_param not in cv_results.columns:
        return pd.Series()
    
    # Encontrar columna de score
    score_col = [col for col in cv_results.columns if 'mean_test' in col][0]
    
    impact = cv_results.groupby(full_param)[score_col].mean().sort_values(ascending=False)
    return impact
