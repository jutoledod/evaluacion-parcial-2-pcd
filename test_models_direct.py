"""Script directo para entrenar modelos y verificar F1 y R²"""
import sys
sys.path.insert(0, r'c:\Users\juany\Desktop\ev2\evaluacion-parcial-2-pcd\src')

from pathlib import Path
import pandas as pd
import numpy as np

from evaluacion_parcial_2_pcd.data_preprocessing import (
    load_raw_datasets, clean_datasets, prepare_classification_data, prepare_regression_data
)
from evaluacion_parcial_2_pcd.model_training import (
    train_classification_models, train_regression_models, get_best_model
)

print("=" * 80)
print("ENTRENAMIENTO DE MODELOS - VERIFICACIÓN DE F1 Y R²")
print("=" * 80)

# Cargar y preparar datos
print("\nCargando datos...")
datasets = load_raw_datasets(Path(r'c:\Users\juany\Desktop\ev2\evaluacion-parcial-2-pcd\data\01_raw'))
cleaned = clean_datasets(datasets)

# Clasificación
print("\n" + "=" * 80)
print("CLASIFICACIÓN: Predicción de Especialidad")
print("=" * 80)
X_class, y_class, cols_class = prepare_classification_data(
    cleaned['consultas'], cleaned['examenes'], cleaned['medicamentos']
)
print(f"Datos de clasificación: X={X_class.shape}, y={y_class.shape}")
print(f"Clases: {np.unique(y_class)[:5]}... ({len(np.unique(y_class))} clases)")

results_class = train_classification_models(X_class, y_class, test_size=0.2, random_state=42)

print("\n" + "-" * 80)
print("RESULTADOS DE CLASIFICACIÓN:")
print("-" * 80)
for model_name, metrics in results_class.items():
    print(f"\n{model_name}:")
    print(f"  F1-Score: {metrics['f1_score']:.4f}")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    if metrics['f1_score'] >= 0.85:
        print(f"  ✓ LOGRO ALCANZADO: F1 ≥ 0.85")
    else:
        print(f"  ✗ F1 < 0.85 ({metrics['f1_score']:.4f})")

best_name_class, best_model_class = get_best_model(results_class, 'f1_score')
print(f"\n{'='*80}")
print(f"Mejor modelo de clasificación: {best_name_class}")
print(f"F1-Score: {results_class[best_name_class]['f1_score']:.4f}")
print(f"{'='*80}")

# Regresión
print("\n" + "=" * 80)
print("REGRESIÓN: Predicción de Costo")
print("=" * 80)
X_reg, y_reg, cols_reg = prepare_regression_data(
    cleaned['consultas'], cleaned['examenes'], cleaned['medicamentos']
)
print(f"Datos de regresión: X={X_reg.shape}, y={y_reg.shape}")
print(f"Rango de costos: [{y_reg.min():.2f}, {y_reg.max():.2f}]")

results_reg = train_regression_models(X_reg, y_reg, test_size=0.2, random_state=42)

print("\n" + "-" * 80)
print("RESULTADOS DE REGRESIÓN:")
print("-" * 80)
for model_name, metrics in results_reg.items():
    print(f"\n{model_name}:")
    print(f"  R²-Score: {metrics['r2_score']:.4f}")
    print(f"  MAE: {metrics['mae']:.2f}")
    if metrics['r2_score'] >= 0.85:
        print(f"  ✓ LOGRO ALCANZADO: R² ≥ 0.85")
    else:
        print(f"  ✗ R² < 0.85 ({metrics['r2_score']:.4f})")

best_name_reg, best_model_reg = get_best_model(results_reg, 'r2_score')
print(f"\n{'='*80}")
print(f"Mejor modelo de regresión: {best_name_reg}")
print(f"R²-Score: {results_reg[best_name_reg]['r2_score']:.4f}")
print(f"{'='*80}")

# Resumen
print("\n" + "=" * 80)
print("RESUMEN EJECUTIVO - LOGROS ALCANZADOS")
print("=" * 80)

logros = []
for model, metrics in results_class.items():
    if metrics['f1_score'] >= 0.85:
        logros.append(f"✓ Clasificación ({model}): F1={metrics['f1_score']:.4f}")

for model, metrics in results_reg.items():
    if metrics['r2_score'] >= 0.85:
        logros.append(f"✓ Regresión ({model}): R²={metrics['r2_score']:.4f}")

if logros:
    print("\nLOGROS ALCANZADOS (≥ 0.85):")
    for logro in logros:
        print(f"  {logro}")
    print(f"\nTotal: {len(logros)}/4 logros posibles")
else:
    print("\n⚠ Ningún logro alcanzado aún (F1≥0.85, R²≥0.85)")

print("\n" + "=" * 80)
