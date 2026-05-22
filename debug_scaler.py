"""Test StandardScaler con datos"""
import sys
sys.path.insert(0, r'c:\Users\juany\Desktop\ev2\evaluacion-parcial-2-pcd\src')

import pandas as pd
import numpy as np
from pathlib import Path
from evaluacion_parcial_2_pcd.data_preprocessing import (
    load_raw_datasets, clean_datasets, aggregate_features
)
from sklearn.preprocessing import StandardScaler

# Cargar y limpiar datos
datasets = load_raw_datasets(Path(r'c:\Users\juany\Desktop\ev2\evaluacion-parcial-2-pcd\data\01_raw'))
cleaned = clean_datasets(datasets)
consultas = cleaned['consultas']
examenes = cleaned['examenes']
medicamentos = cleaned['medicamentos']

# Agregar features
X = aggregate_features(consultas, examenes, medicamentos)
print(f"X antes de escalar:\n{X.describe()}\n")

# Escalar
scaler = StandardScaler()
try:
    X_scaled = scaler.fit_transform(X)
    print(f"X_scaled shape: {X_scaled.shape}")
    print(f"X_scaled stats:\n{pd.DataFrame(X_scaled).describe()}\n")
    
    # Verificar NaN e inf
    print(f"NaN: {np.isnan(X_scaled).sum()}")
    print(f"Inf: {np.isinf(X_scaled).sum()}")
    
    # Convertir a números si hay problemas
    X_cleaned = np.nan_to_num(X_scaled, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"\nAfter nan_to_num:")
    print(f"NaN: {np.isnan(X_cleaned).sum()}")
    print(f"Inf: {np.isinf(X_cleaned).sum()}")
    
except Exception as e:
    print(f"Error durante escalado: {e}")
    import traceback
    traceback.print_exc()
