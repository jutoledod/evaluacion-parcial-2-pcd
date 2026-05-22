"""Optimización de hiperparámetros para mejorar F1-Score"""
import sys
sys.path.insert(0, r'c:\Users\juany\Desktop\ev2\evaluacion-parcial-2-pcd\src')

from pathlib import Path
import numpy as np
import pandas as pd
from time import time

from evaluacion_parcial_2_pcd.data_preprocessing import (
    load_raw_datasets, clean_datasets, prepare_classification_data
)
from evaluacion_parcial_2_pcd.hyperparameter_tuning import (
    random_search_svm_classification
)
from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

print("="*80)
print("OPTIMIZACIÓN DE HIPERPARÁMETROS PARA CLASIFICACIÓN")
print("="*80)

# Cargar y preparar datos
datasets = load_raw_datasets(Path(r'c:\Users\juany\Desktop\ev2\evaluacion-parcial-2-pcd\data\01_raw'))
cleaned = clean_datasets(datasets)

X_class, y_class, cols_class = prepare_classification_data(
    cleaned['consultas'], cleaned['examenes'], cleaned['medicamentos']
)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X_class, y_class, test_size=0.2, random_state=42, stratify=y_class
)

print(f"\nDatos: {X_train.shape} train, {X_test.shape} test")
print(f"Clases: {np.unique(y_train)}")

# Optimización Random Forest
print("\n" + "="*80)
print("RANDOM FOREST - Búsqueda Aleatoria")
print("="*80)

param_dist_rf = {
    'n_estimators': [100, 200, 300, 500],
    'max_depth': [10, 20, 30, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2'],
}

rf_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', RandomForestClassifier(random_state=42, class_weight='balanced', n_jobs=-1))
])

rf_search = RandomizedSearchCV(
    rf_pipeline, 
    param_distributions={'model__' + k: v for k, v in param_dist_rf.items()},
    n_iter=50,
    cv=5,
    scoring='f1_weighted',
    random_state=42,
    n_jobs=-1,
    verbose=0
)

start = time()
rf_search.fit(X_train, y_train)
elapsed = time() - start

print(f"\nTiempo de búsqueda: {elapsed:.1f}s")
print(f"Mejor F1 (CV): {rf_search.best_score_:.4f}")
print(f"F1 en Test: {rf_search.score(X_test, y_test):.4f}")
print(f"Mejores parámetros:")
for k, v in rf_search.best_params_.items():
    print(f"  {k}: {v}")

# Optimización Gradient Boosting
print("\n" + "="*80)
print("GRADIENT BOOSTING - Búsqueda Aleatoria")
print("="*80)

param_dist_gb = {
    'n_estimators': [100, 200, 300],
    'learning_rate': [0.01, 0.05, 0.1],
    'max_depth': [3, 5, 7, 10],
    'subsample': [0.8, 0.9, 1.0],
    'max_features': ['sqrt', 'log2'],
}

gb_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', GradientBoostingClassifier(random_state=42))
])

gb_search = RandomizedSearchCV(
    gb_pipeline,
    param_distributions={'model__' + k: v for k, v in param_dist_gb.items()},
    n_iter=50,
    cv=5,
    scoring='f1_weighted',
    random_state=42,
    n_jobs=-1,
    verbose=0
)

start = time()
gb_search.fit(X_train, y_train)
elapsed = time() - start

print(f"\nTiempo de búsqueda: {elapsed:.1f}s")
print(f"Mejor F1 (CV): {gb_search.best_score_:.4f}")
print(f"F1 en Test: {gb_search.score(X_test, y_test):.4f}")
print(f"Mejores parámetros:")
for k, v in gb_search.best_params_.items():
    print(f"  {k}: {v}")

# SVM con RandomSearch
print("\n" + "="*80)
print("SVM - Búsqueda Aleatoria")
print("="*80)

from sklearn.svm import SVC

param_dist_svm = {
    'C': [0.1, 1, 10, 100],
    'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
    'kernel': ['rbf', 'poly'],
}

svm_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', SVC(random_state=42, class_weight='balanced'))
])

svm_search = RandomizedSearchCV(
    svm_pipeline,
    param_distributions={'model__' + k: v for k, v in param_dist_svm.items()},
    n_iter=30,
    cv=5,
    scoring='f1_weighted',
    random_state=42,
    n_jobs=-1,
    verbose=0
)

start = time()
svm_search.fit(X_train, y_train)
elapsed = time() - start

print(f"\nTiempo de búsqueda: {elapsed:.1f}s")
print(f"Mejor F1 (CV): {svm_search.best_score_:.4f}")
print(f"F1 en Test: {svm_search.score(X_test, y_test):.4f}")
print(f"Mejores parámetros:")
for k, v in svm_search.best_params_.items():
    print(f"  {k}: {v}")

# Resumen
print("\n" + "="*80)
print("RESUMEN - MEJORES MODELOS OPTIMIZADOS")
print("="*80)

scores = [
    ("Random Forest", rf_search.score(X_test, y_test)),
    ("Gradient Boosting", gb_search.score(X_test, y_test)),
    ("SVM", svm_search.score(X_test, y_test)),
]

for name, score in sorted(scores, key=lambda x: x[1], reverse=True):
    status = "✓ LOGRO" if score >= 0.85 else "✗"
    print(f"{name:20s}: F1={score:.4f} {status}")

print("\n" + "="*80)
