"""Nodos para optimización de hiperparámetros"""
from typing import Dict, Any
import pandas as pd
from evaluacion_parcial_2_pcd.data_preprocessing import prepare_classification_data, prepare_regression_data
from evaluacion_parcial_2_pcd.hyperparameter_tuning import (
    grid_search_rf_classification, grid_search_rf_regression,
    random_search_svm_classification, random_search_svr_regression
)


def optimize_classification_hyperparameters(cleaned_data: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """Optimiza hiperparámetros para clasificación"""
    consultas = cleaned_data['consultas']
    examenes = cleaned_data['examenes']
    medicamentos = cleaned_data['medicamentos']
    
    X_scaled, y, _ = prepare_classification_data(consultas, examenes, medicamentos)
    
    # GridSearchCV para Random Forest
    rf_results = grid_search_rf_classification(X_scaled, y, cv=5, random_state=42)
    
    # RandomizedSearchCV para SVM
    svm_results = random_search_svm_classification(X_scaled, y, cv=5, random_state=42, n_iter=20)
    
    return {
        'rf_gridsearch': rf_results,
        'svm_randomsearch': svm_results
    }


def optimize_regression_hyperparameters(cleaned_data: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """Optimiza hiperparámetros para regresión"""
    consultas = cleaned_data['consultas']
    examenes = cleaned_data['examenes']
    medicamentos = cleaned_data['medicamentos']
    
    X_scaled, y, _ = prepare_regression_data(consultas, examenes, medicamentos)
    
    # GridSearchCV para Random Forest
    rf_results = grid_search_rf_regression(X_scaled, y, cv=5, random_state=42)
    
    # RandomizedSearchCV para SVR
    svr_results = random_search_svr_regression(X_scaled, y, cv=5, random_state=42, n_iter=20)
    
    return {
        'rf_gridsearch': rf_results,
        'svr_randomsearch': svr_results
    }
