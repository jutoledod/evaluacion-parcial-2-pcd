"""
Módulo de Preparación de Datos

Funciones para limpiar, transformar y preparar datos para modelado.
Incluye validación, detección de valores faltantes y generación de features.
"""

from pathlib import Path
from typing import Dict, Tuple, Optional
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline


def load_raw_datasets(data_path: Path) -> Dict[str, pd.DataFrame]:
    """
    Carga los 4 datasets crudos.
    
    Args:
        data_path: Ruta a la carpeta data/01_raw/
        
    Returns:
        Diccionario con dataframes cargados
        
    Raises:
        FileNotFoundError: Si algún CSV no existe
    """
    datasets = {}
    csv_files = {
        'pacientes': 'pacientes.csv',
        'consultas': 'consultas.csv',
        'examenes': 'examenes.csv',
        'medicamentos': 'medicamentos.csv'
    }
    
    for name, filename in csv_files.items():
        filepath = data_path / filename
        if not filepath.exists():
            raise FileNotFoundError(f"Archivo no encontrado: {filepath}")
        datasets[name] = pd.read_csv(filepath)
    
    return datasets


def clean_datasets(datasets: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """
    Limpia los datasets: remove valores faltantes, duplicados y convierte tipos.
    Normaliza especialidades a formato consistente.
    
    Args:
        datasets: Diccionario de dataframes crudos
        
    Returns:
        Diccionario de dataframes limpios
    """
    cleaned = {}
    
    # Limpieza de consultas
    consultas = datasets['consultas'].copy()
    consultas['costo'] = pd.to_numeric(consultas['costo'], errors='coerce')
    consultas = consultas.dropna(subset=['costo', 'diagnostico_principal', 'id_paciente'])
    
    # Normalizar especialidades: minúsculas y sin espacios extras
    if 'especialidad' in consultas.columns:
        consultas['especialidad'] = (
            consultas['especialidad']
            .str.strip()  # Remover espacios al inicio/final
            .str.lower()  # Convertir a minúsculas
            .str.replace(r'\s+', ' ', regex=True)  # Normalizar espacios múltiples
        )
    
    cleaned['consultas'] = consultas
    
    # Limpieza de examenes
    examenes = datasets['examenes'].copy()
    examenes = examenes.dropna(subset=['id_consulta', 'resultado'])
    cleaned['examenes'] = examenes
    
    # Limpieza de medicamentos
    medicamentos = datasets['medicamentos'].copy()
    medicamentos['costo_unitario'] = pd.to_numeric(medicamentos['costo_unitario'], errors='coerce')
    medicamentos = medicamentos.dropna(subset=['costo_unitario', 'id_consulta'])
    cleaned['medicamentos'] = medicamentos
    
    # Limpieza de pacientes
    pacientes = datasets['pacientes'].copy()
    pacientes = pacientes.dropna(subset=['id_paciente'])
    cleaned['pacientes'] = pacientes
    
    return cleaned


def aggregate_features(consultas: pd.DataFrame, 
                       examenes: pd.DataFrame, 
                       medicamentos: pd.DataFrame) -> pd.DataFrame:
    """
    Agrega features de examenes y medicamentos a nivel de consulta.
    
    Args:
        consultas: DataFrame de consultas
        examenes: DataFrame de examenes
        medicamentos: DataFrame de medicamentos
        
    Returns:
        DataFrame con features agregados (sin NaN)
    """
    # Features de examenes
    exam_features = examenes.groupby('id_consulta').agg({
        'resultado': ['mean', 'std', 'min', 'max', 'count']
    }).fillna(0)
    exam_features.columns = ['exam_mean', 'exam_std', 'exam_min', 'exam_max', 'exam_count']
    exam_features = exam_features.reset_index()
    
    # Features de medicamentos
    med_features = medicamentos.groupby('id_consulta').agg({
        'costo_unitario': ['sum', 'mean', 'count'],
        'duracion_dias': 'mean'
    }).fillna(0)
    med_features.columns = ['med_cost_total', 'med_cost_mean', 'med_count', 'med_duration_mean']
    med_features = med_features.reset_index()
    
    # Merge con consultas - usar left join para garantizar todas las consultas
    X = consultas[['id_consulta', 'costo']].copy()
    X = X.merge(exam_features, on='id_consulta', how='left')
    X = X.merge(med_features, on='id_consulta', how='left')
    X = X.drop('id_consulta', axis=1)
    
    # Reemplazar todos los NaN con 0
    X = X.fillna(0)
    
    # Validar que no queden NaN (seguridad adicional)
    if X.isnull().any().any():
        X = X.fillna(0)
    
    return X


def prepare_classification_data(consultas: pd.DataFrame,
                                examenes: pd.DataFrame,
                                medicamentos: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Prepara datos para clasificación (predecir especialidad).
    
    Args:
        consultas, examenes, medicamentos: DataFrames limpios
        
    Returns:
        Tupla (X_scaled, y, column_names)
    """
    # Primero eliminar filas donde especialidad es NaN
    consultas_clean = consultas[pd.notna(consultas['especialidad'])].copy()
    
    X = aggregate_features(consultas_clean, examenes, medicamentos)
    y = consultas_clean['especialidad'].values
    
    # Escalar (sin Pipeline aquí - solo preparación)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Asegurar que no haya NaN después de escalar
    X_scaled = np.nan_to_num(X_scaled, nan=0.0)
    
    return X_scaled, y, X.columns.tolist()


def prepare_regression_data(consultas: pd.DataFrame,
                            examenes: pd.DataFrame,
                            medicamentos: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Prepara datos para regresión (predecir costo).
    
    Args:
        consultas, examenes, medicamentos: DataFrames limpios
        
    Returns:
        Tupla (X_scaled, y, column_names)
    """
    X = aggregate_features(consultas, examenes, medicamentos)
    y = consultas['costo'].values
    
    # Escalar
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Asegurar que no haya NaN después de escalar
    X_scaled = np.nan_to_num(X_scaled, nan=0.0)
    
    return X_scaled, y, X.columns.tolist()


def prepare_unsupervised_data(consultas: pd.DataFrame,
                              examenes: pd.DataFrame,
                              medicamentos: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """
    Prepara datos para clustering y PCA.
    
    Args:
        consultas, examenes, medicamentos: DataFrames limpios
        
    Returns:
        Tupla (X_scaled, column_names)
    """
    X = aggregate_features(consultas, examenes, medicamentos)
    
    # Escalar
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled, X.columns.tolist()
