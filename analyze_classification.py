"""Análisis de la clasificación para identificar problema"""
import sys
sys.path.insert(0, r'c:\Users\juany\Desktop\ev2\evaluacion-parcial-2-pcd\src')

from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from evaluacion_parcial_2_pcd.data_preprocessing import (
    load_raw_datasets, clean_datasets, prepare_classification_data
)

# Cargar datos
datasets = load_raw_datasets(Path(r'c:\Users\juany\Desktop\ev2\evaluacion-parcial-2-pcd\data\01_raw'))
cleaned = clean_datasets(datasets)

# Clasificación
X_class, y_class, cols_class = prepare_classification_data(
    cleaned['consultas'], cleaned['examenes'], cleaned['medicamentos']
)

print("="*80)
print("ANÁLISIS DE DATOS DE CLASIFICACIÓN")
print("="*80)

# Distribución de clases
print("\nDistribución de clases:")
unique, counts = np.unique(y_class, return_counts=True)
for cls, count in sorted(zip(unique, counts), key=lambda x: x[1], reverse=True):
    pct = (count / len(y_class)) * 100
    print(f"  '{cls}': {count:3d} ({pct:5.1f}%)")

print(f"\nTotal de clases: {len(unique)}")
print(f"Muestras totales: {len(y_class)}")
print(f"Muestras por clase (promedio): {len(y_class) / len(unique):.1f}")

# Análisis de desbalance
imbalance_ratio = counts.max() / counts.min()
print(f"\nRatio de desbalance: {imbalance_ratio:.1f}x")

# Análisis de features
print(f"\nFeatures ({len(cols_class)}):")
for i, col in enumerate(cols_class):
    print(f"  {i+1}. {col}")

# Split y análisis
X_train, X_test, y_train, y_test = train_test_split(
    X_class, y_class, test_size=0.2, random_state=42, stratify=y_class
)

print(f"\nTrain-Test split:")
print(f"  Train: {X_train.shape[0]} muestras")
print(f"  Test: {X_test.shape[0]} muestras")

# Distribución en test
print(f"\nDistribución en Test:")
unique_test, counts_test = np.unique(y_test, return_counts=True)
for cls, count in sorted(zip(unique_test, counts_test), key=lambda x: x[1], reverse=True)[:10]:
    pct = (count / len(y_test)) * 100
    print(f"  '{cls}': {count:3d} ({pct:5.1f}%)")

print("\n" + "="*80)
print("CONCLUSIÓN")
print("="*80)
print(f"""
El problema de clasificación es complejo:
- 32 clases con un desbalance de {imbalance_ratio:.1f}x
- Pocas muestras por clase (en promedio {len(y_class)/len(unique):.0f})
- Los modelos simples tienen dificultad con tantas clases

Recomendaciones:
1. Usar GridSearchCV/RandomizedSearchCV para optimizar hiperparámetros
2. Agrupar especialidades relacionadas
3. Usar técnicas de balanceo de clases (class_weight='balanced')
4. Probar modelos más complejos (XGBoost, etc.)
""")
