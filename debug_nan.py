"""Script de debugging para identificar NaN en datos"""
import sys
sys.path.insert(0, r'c:\Users\juany\Desktop\ev2\evaluacion-parcial-2-pcd\src')

import pandas as pd
import numpy as np
from pathlib import Path
from evaluacion_parcial_2_pcd.data_preprocessing import (
    load_raw_datasets, clean_datasets, aggregate_features, 
    prepare_classification_data
)

# Cargar y limpiar datos
print("=" * 80)
print("PASO 1: Cargando datos crudos...")
datasets = load_raw_datasets(Path(r'c:\Users\juany\Desktop\ev2\evaluacion-parcial-2-pcd\data\01_raw'))
print(f"✓ Datos cargados: {list(datasets.keys())}")

print("\n" + "=" * 80)
print("PASO 2: Limpiando datos...")
cleaned = clean_datasets(datasets)
consultas = cleaned['consultas']
examenes = cleaned['examenes']
medicamentos = cleaned['medicamentos']

print(f"Consultas: {consultas.shape}, NaN: {consultas.isnull().sum().sum()}")
print(f"Examenes: {examenes.shape}, NaN: {examenes.isnull().sum().sum()}")
print(f"Medicamentos: {medicamentos.shape}, NaN: {medicamentos.isnull().sum().sum()}")

print("\n" + "=" * 80)
print("PASO 3: Agregando features...")
X = aggregate_features(consultas, examenes, medicamentos)
print(f"X agregado: {X.shape}")
print(f"Tipos de datos:\n{X.dtypes}")
print(f"NaN en X: {X.isnull().sum().sum()}")
if X.isnull().sum().sum() > 0:
    print(f"Columnas con NaN: {X.columns[X.isnull().any()].tolist()}")
    print(f"Filas con NaN:\n{X[X.isnull().any(axis=1)]}")

print("\n" + "=" * 80)
print("PASO 4: Preparando datos de clasificación...")
X_scaled, y, columns = prepare_classification_data(consultas, examenes, medicamentos)
print(f"X_scaled: {X_scaled.shape}")
print(f"y: {y.shape}")
print(f"NaN en X_scaled: {np.isnan(X_scaled).sum()}")
print(f"Infinitos en X_scaled: {np.isinf(X_scaled).sum()}")
if np.isnan(X_scaled).sum() > 0:
    print(f"Ubicaciones con NaN: {np.argwhere(np.isnan(X_scaled))[:10]}")
if np.isinf(X_scaled).sum() > 0:
    print(f"Ubicaciones con inf: {np.argwhere(np.isinf(X_scaled))[:10]}")

print("\n✓ Debugging completado")
