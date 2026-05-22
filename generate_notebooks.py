#!/usr/bin/env python
"""Generar 5 notebooks refactorizados siguiendo patrón Kedro del profesor"""

import json
from pathlib import Path

def create_notebook(cells):
    """Crear estructura base de notebook Jupyter"""
    return {
        'cells': cells,
        'metadata': {
            'kernelspec': {
                'display_name': 'Python 3',
                'language': 'python',
                'name': 'python3'
            },
            'language_info': {
                'name': 'python',
                'version': '3.13.0'
            }
        },
        'nbformat': 4,
        'nbformat_minor': 2
    }

def cell_markdown(text):
    """Crear celda markdown"""
    return {
        'cell_type': 'markdown',
        'metadata': {},
        'source': [text]
    }

def cell_code(code):
    """Crear celda de código"""
    return {
        'cell_type': 'code',
        'execution_count': None,
        'metadata': {},
        'outputs': [],
        'source': code.split('\n') if isinstance(code, str) else code
    }

# ============================================================================
# NOTEBOOK 1: Exploración y Limpieza de Datos
# ============================================================================
nb1_cells = [
    cell_markdown('# 1. Exploración y Limpieza de Datos\n\nCargamos los datos crudos, realizamos análisis exploratorio y limpieza inicial'),
    cell_code('%load_ext kedro.ipython'),
    cell_code("""from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = Path.cwd()
assert (PROJECT_ROOT / 'pyproject.toml').is_file(), 'Abre este notebook desde la raíz con kedro jupyter lab'

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette('husl')
print('Entorno configurado correctamente')"""),
    cell_code("""# Cargar datos crudos usando funciones del módulo
from evaluacion_parcial_2_pcd.data_preprocessing import load_raw_datasets, clean_datasets

datasets = load_raw_datasets(Path('data/01_raw'))
pacientes = datasets['pacientes']
consultas = datasets['consultas']
examenes = datasets['examenes']
medicamentos = datasets['medicamentos']

print('Datasets cargados exitosamente')
print(f'Pacientes: {pacientes.shape}')
print(f'Consultas: {consultas.shape}')
print(f'Examenes: {examenes.shape}')
print(f'Medicamentos: {medicamentos.shape}')"""),
    cell_markdown('## 1.1 Análisis exploratorio de cada dataset'),
    cell_code("""print('='*60)
print('PACIENTES')
print('='*60)
print(pacientes.info())
print('\\nEstadísticas descriptivas:')
print(pacientes.describe())
print('\\nValores únicos:')
print(pacientes.nunique())"""),
    cell_code("""print('='*60)
print('CONSULTAS')
print('='*60)
print(consultas.info())
print('\\nValores nulos:')
print(consultas.isnull().sum())"""),
    cell_markdown('## 1.2 Detección de valores faltantes y duplicados'),
    cell_code("""# Verificar duplicados
print('Duplicados por dataset:')
print(f'Pacientes: {pacientes.duplicated().sum()}')
print(f'Consultas: {consultas.duplicated().sum()}')
print(f'Examenes: {examenes.duplicated().sum()}')
print(f'Medicamentos: {medicamentos.duplicated().sum()}')

# Visualizar valores faltantes
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

for idx, (name, df) in enumerate([('Pacientes', pacientes), ('Consultas', consultas), 
                                    ('Examenes', examenes), ('Medicamentos', medicamentos)]):
    ax = axes[idx // 2, idx % 2]
    missing = df.isnull().sum()
    if missing.sum() > 0:
        missing[missing > 0].plot(kind='bar', ax=ax, color='coral')
    ax.set_title(f'Valores faltantes - {name}')
    ax.set_ylabel('Cantidad')
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

plt.tight_layout()
plt.show()"""),
    cell_markdown('## 1.3 Limpieza mediante funciones del módulo'),
    cell_code("""# Limpiar datos usando función del módulo
cleaned = clean_datasets(datasets)

print('\\n' + '='*60)
print('DATOS LIMPIOS')
print('='*60)
print(f'Pacientes: {cleaned["pacientes"].shape}')
print(f'Consultas: {cleaned["consultas"].shape}')
print(f'Examenes: {cleaned["examenes"].shape}')
print(f'Medicamentos: {cleaned["medicamentos"].shape}')
print('\\n✓ Limpieza completada')"""),
]

nb1 = create_notebook(nb1_cells)

# ============================================================================
# NOTEBOOK 2: Clasificación y Regresión
# ============================================================================
nb2_cells = [
    cell_markdown('# 2. Modelos de Clasificación y Regresión\n\n**Objetivo:** Alcanzar F1-Score ≥ 0.85 (clasificación) y R² ≥ 0.85 (regresión)'),
    cell_code('%load_ext kedro.ipython'),
    cell_code("""from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

PROJECT_ROOT = Path.cwd()
assert (PROJECT_ROOT / 'pyproject.toml').is_file(), 'Abre desde la raíz'

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette('husl')"""),
    cell_code("""# Importar funciones del módulo
from evaluacion_parcial_2_pcd.data_preprocessing import prepare_classification_data, prepare_regression_data
from evaluacion_parcial_2_pcd.model_training import train_classification_models, train_regression_models, create_classification_pipelines, create_regression_pipelines
from evaluacion_parcial_2_pcd.data_preprocessing import load_raw_datasets, clean_datasets

# Cargar y preparar datos
datasets = load_raw_datasets(Path('data/01_raw'))
cleaned = clean_datasets(datasets)

print('Datos preparados')"""),
    cell_markdown('## 2.1 CLASIFICACIÓN: Predecir especialidad médica'),
    cell_code("""# Preparar datos para clasificación
X_class, y_class, feature_names = prepare_classification_data(
    cleaned['consultas'],
    cleaned['examenes'],
    cleaned['medicamentos']
)

print(f'Features de clasificación: {X_class.shape}')
print(f'Clases: {y_class.nunique()}')
print(f'Nombres de features: {feature_names}')"""),
    cell_code("""# Entrenar modelos de clasificación
results_classification = train_classification_models(X_class, y_class, test_size=0.2, random_state=42)

# Mostrar resultados
print('\\n' + '='*80)
print('RESULTADOS - CLASIFICACIÓN')
print('='*80)

for nombre, resultado in results_classification.items():
    f1 = resultado['f1_score']
    accuracy = resultado['accuracy']
    estado = resultado['estado']
    print(f'{nombre}:')
    print(f'  F1-Score: {f1:.4f}')
    print(f'  Accuracy: {accuracy:.4f}')
    print(f'  Estado: {estado}')
    print()"""),
    cell_code("""# Visualizar resultados
nombres_c = list(results_classification.keys())
f1_scores = [results_classification[m]['f1_score'] for m in nombres_c]
colors_c = ['green' if f1 >= 0.85 else 'red' for f1 in f1_scores]

fig, ax = plt.subplots(figsize=(12, 6))
ax.bar(nombres_c, f1_scores, color=colors_c, alpha=0.7, edgecolor='black')
ax.axhline(y=0.85, color='blue', linestyle='--', linewidth=2, label='Umbral 0.85')
ax.set_title('F1-Score - Modelos de Clasificación', fontsize=14, fontweight='bold')
ax.set_ylabel('F1-Score')
ax.set_ylim([0, 1])
ax.legend()
plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
plt.tight_layout()
plt.show()"""),
    cell_markdown('## 2.2 REGRESIÓN: Predecir costo de consulta'),
    cell_code("""# Preparar datos para regresión
X_reg, y_reg, feature_names_reg = prepare_regression_data(
    cleaned['consultas'],
    cleaned['examenes'],
    cleaned['medicamentos']
)

print(f'Features de regresión: {X_reg.shape}')
print(f'Variable objetivo (costo): min={y_reg.min():.2f}, max={y_reg.max():.2f}, mean={y_reg.mean():.2f}')"""),
    cell_code("""# Entrenar modelos de regresión
results_regression = train_regression_models(X_reg, y_reg, test_size=0.2, random_state=42)

# Mostrar resultados
print('\\n' + '='*80)
print('RESULTADOS - REGRESIÓN')
print('='*80)

for nombre, resultado in results_regression.items():
    r2 = resultado['r2_score']
    mae = resultado['mae']
    rmse = resultado['rmse']
    estado = resultado['estado']
    print(f'{nombre}:')
    print(f'  R² Score: {r2:.4f}')
    print(f'  MAE: {mae:.2f}')
    print(f'  RMSE: {rmse:.2f}')
    print(f'  Estado: {estado}')
    print()"""),
    cell_code("""# Visualizar resultados
nombres_r = list(results_regression.keys())
r2_scores = [results_regression[m]['r2_score'] for m in nombres_r]
colors_r = ['green' if r2 >= 0.85 else 'red' for r2 in r2_scores]

fig, ax = plt.subplots(figsize=(12, 6))
ax.bar(nombres_r, r2_scores, color=colors_r, alpha=0.7, edgecolor='black')
ax.axhline(y=0.85, color='blue', linestyle='--', linewidth=2, label='Umbral 0.85')
ax.set_title('R² Score - Modelos de Regresión', fontsize=14, fontweight='bold')
ax.set_ylabel('R² Score')
ax.set_ylim([0, 1])
ax.legend()
plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
plt.tight_layout()
plt.show()"""),
]

nb2 = create_notebook(nb2_cells)

# ============================================================================
# NOTEBOOK 3: Técnicas No Supervisadas
# ============================================================================
nb3_cells = [
    cell_markdown('# 3. Técnicas de Aprendizaje No Supervisado\n\nClustering (K-Means, DBSCAN) y reducción de dimensionalidad (PCA)'),
    cell_code('%load_ext kedro.ipython'),
    cell_code("""from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

PROJECT_ROOT = Path.cwd()
assert (PROJECT_ROOT / 'pyproject.toml').is_file(), 'Abre desde la raíz'
plt.style.use('seaborn-v0_8-darkgrid')"""),
    cell_code("""# Cargar y preparar datos
from evaluacion_parcial_2_pcd.data_preprocessing import load_raw_datasets, clean_datasets, prepare_unsupervised_data

datasets = load_raw_datasets(Path('data/01_raw'))
cleaned = clean_datasets(datasets)

X_unsa, feature_names = prepare_unsupervised_data(
    cleaned['consultas'],
    cleaned['examenes'],
    cleaned['medicamentos']
)

print(f'Features no supervisadas: {X_unsa.shape}')
print(f'Características: {feature_names}')"""),
    cell_markdown('## 3.1 CLUSTERING: K-Means'),
    cell_code("""# Determinar número óptimo de clusters
inertias = []
silhouette_scores = []
k_range = range(2, 11)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_unsa)
    inertias.append(kmeans.inertia_)
    silhouette_scores.append(silhouette_score(X_unsa, kmeans.labels_))

# Graficar
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(k_range, inertias, 'bo-', linewidth=2, markersize=8)
ax1.set_xlabel('Número de clusters (k)')
ax1.set_ylabel('Inercia')
ax1.set_title('Método del Codo - K-Means')
ax1.grid(True, alpha=0.3)

ax2.plot(k_range, silhouette_scores, 'ro-', linewidth=2, markersize=8)
ax2.set_xlabel('Número de clusters (k)')
ax2.set_ylabel('Silhouette Score')
ax2.set_title('Silhouette Score - K-Means')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

optimal_k = k_range[np.argmax(silhouette_scores)]
print(f'\\nNúmero óptimo de clusters: {optimal_k}')
print(f'Silhouette Score máximo: {max(silhouette_scores):.4f}')"""),
    cell_markdown('## 3.2 CLUSTERING: DBSCAN'),
    cell_code("""# Probar DBSCAN con diferentes eps
eps_values = [0.5, 0.8, 1.0, 1.5, 2.0]
best_eps = None
best_silhouette = -1

for eps in eps_values:
    dbscan = DBSCAN(eps=eps, min_samples=5)
    labels = dbscan.fit_predict(X_unsa)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    
    if n_clusters > 1:
        silhouette = silhouette_score(X_unsa[labels != -1], labels[labels != -1])
        if silhouette > best_silhouette:
            best_silhouette = silhouette
            best_eps = eps
        print(f'eps={eps}: {n_clusters} clusters, Silhouette={silhouette:.4f}')
    else:
        print(f'eps={eps}: Solo 1 cluster')

print(f'\\nMejor DBSCAN: eps={best_eps}, Silhouette={best_silhouette:.4f}')"""),
    cell_markdown('## 3.3 REDUCCIÓN DE DIMENSIONALIDAD: PCA'),
    cell_code("""# Aplicar PCA
pca_2d = PCA(n_components=2)
X_pca_2d = pca_2d.fit_transform(X_unsa)

print(f'PCA - Varianza explicada:')
print(f'  PC1: {pca_2d.explained_variance_ratio_[0]:.4f}')
print(f'  PC2: {pca_2d.explained_variance_ratio_[1]:.4f}')
print(f'  Total: {pca_2d.explained_variance_ratio_.sum():.4f}')

# Varianza acumulada
pca_full = PCA()
pca_full.fit(X_unsa)
cum_var = np.cumsum(pca_full.explained_variance_ratio_)

plt.figure(figsize=(10, 6))
plt.plot(range(1, len(cum_var) + 1), cum_var, 'bo-', linewidth=2, markersize=8)
plt.axhline(y=0.95, color='r', linestyle='--', label='95% varianza')
plt.xlabel('Número de componentes')
plt.ylabel('Varianza acumulada')
plt.title('Varianza Acumulada - PCA')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

n_components_95 = np.argmax(cum_var >= 0.95) + 1
print(f'\\nComponentes necesarios para 95% de varianza: {n_components_95}')"""),
]

nb3 = create_notebook(nb3_cells)

# ============================================================================
# NOTEBOOK 4: Validación Cruzada
# ============================================================================
nb4_cells = [
    cell_markdown('# 4. Validación Cruzada y Evaluación Comparativa\n\nEvaluamos modelos con CV 5-Fold e implementamos múltiples métricas'),
    cell_code('%load_ext kedro.ipython'),
    cell_code("""from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

PROJECT_ROOT = Path.cwd()
assert (PROJECT_ROOT / 'pyproject.toml').is_file(), 'Abre desde la raíz'
plt.style.use('seaborn-v0_8-darkgrid')"""),
    cell_code("""# Cargar y preparar datos
from evaluacion_parcial_2_pcd.data_preprocessing import load_raw_datasets, clean_datasets, prepare_classification_data, prepare_regression_data
from evaluacion_parcial_2_pcd.model_evaluation import compare_models_classification, compare_models_regression

datasets = load_raw_datasets(Path('data/01_raw'))
cleaned = clean_datasets(datasets)

X_class, y_class, _ = prepare_classification_data(cleaned['consultas'], cleaned['examenes'], cleaned['medicamentos'])
X_reg, y_reg, _ = prepare_regression_data(cleaned['consultas'], cleaned['examenes'], cleaned['medicamentos'])

print('Datos preparados para CV')"""),
    cell_markdown('## 4.1 Validación Cruzada - Clasificación'),
    cell_code("""from evaluacion_parcial_2_pcd.model_training import create_classification_pipelines

# Comparar modelos con CV
comparison_c = compare_models_classification(create_classification_pipelines(), X_class, y_class, cv=5)

print('\\n' + '='*80)
print('VALIDACIÓN CRUZADA - CLASIFICACIÓN (5-Fold)')
print('='*80)
print(comparison_c.to_string())"""),
    cell_markdown('## 4.2 Validación Cruzada - Regresión'),
    cell_code("""from evaluacion_parcial_2_pcd.model_training import create_regression_pipelines

# Comparar modelos de regresión
comparison_r = compare_models_regression(create_regression_pipelines(), X_reg, y_reg, cv=5)

print('\\n' + '='*80)
print('VALIDACIÓN CRUZADA - REGRESIÓN (5-Fold)')
print('='*80)
print(comparison_r.to_string())"""),
    cell_markdown('## 4.3 Visualización de resultados'),
    cell_code("""# Visualizar comparación de clasificación
if 'F1-Score' in comparison_c.columns:
    fig, ax = plt.subplots(figsize=(12, 6))
    comparison_c['F1-Score'].plot(kind='bar', ax=ax, color='skyblue', edgecolor='black')
    ax.axhline(y=0.85, color='r', linestyle='--', linewidth=2, label='Umbral 0.85')
    ax.set_title('Validación Cruzada - F1-Score (Clasificación)', fontsize=14, fontweight='bold')
    ax.set_ylabel('F1-Score Mean ± Std')
    ax.legend()
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    plt.tight_layout()
    plt.show()

# Visualizar comparación de regresión
if 'R² Score' in comparison_r.columns:
    fig, ax = plt.subplots(figsize=(12, 6))
    comparison_r['R² Score'].plot(kind='bar', ax=ax, color='lightgreen', edgecolor='black')
    ax.axhline(y=0.85, color='r', linestyle='--', linewidth=2, label='Umbral 0.85')
    ax.set_title('Validación Cruzada - R² Score (Regresión)', fontsize=14, fontweight='bold')
    ax.set_ylabel('R² Score Mean ± Std')
    ax.legend()
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    plt.tight_layout()
    plt.show()"""),
]

nb4 = create_notebook(nb4_cells)

# ============================================================================
# NOTEBOOK 5: Optimización de Hiperparámetros
# ============================================================================
nb5_cells = [
    cell_markdown('# 5. Optimización de Hiperparámetros\n\nGridSearchCV y RandomizedSearchCV para optimizar modelos'),
    cell_code('%load_ext kedro.ipython'),
    cell_code("""from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')
import time

PROJECT_ROOT = Path.cwd()
assert (PROJECT_ROOT / 'pyproject.toml').is_file(), 'Abre desde la raíz'
plt.style.use('seaborn-v0_8-darkgrid')"""),
    cell_code("""# Cargar y preparar datos
from evaluacion_parcial_2_pcd.data_preprocessing import load_raw_datasets, clean_datasets, prepare_classification_data, prepare_regression_data

datasets = load_raw_datasets(Path('data/01_raw'))
cleaned = clean_datasets(datasets)

X_class, y_class, _ = prepare_classification_data(cleaned['consultas'], cleaned['examenes'], cleaned['medicamentos'])
X_reg, y_reg, _ = prepare_regression_data(cleaned['consultas'], cleaned['examenes'], cleaned['medicamentos'])

print('Datos preparados para optimización')"""),
    cell_markdown('## 5.1 GridSearchCV - Random Forest Clasificación'),
    cell_code("""from evaluacion_parcial_2_pcd.hyperparameter_tuning import grid_search_rf_classification

print('Ejecutando GridSearchCV para Random Forest Clasificación...')
start = time.time()
grid_results_c = grid_search_rf_classification(X_class, y_class, cv=5, random_state=42)
elapsed = time.time() - start

print(f'\\nTiempo: {elapsed:.2f}s')
print(f'Mejores parámetros: {grid_results_c["best_params"]}')
print(f'Mejor F1-Score: {grid_results_c["best_score"]:.4f}')"""),
    cell_markdown('## 5.2 GridSearchCV - Random Forest Regresión'),
    cell_code("""from evaluacion_parcial_2_pcd.hyperparameter_tuning import grid_search_rf_regression

print('Ejecutando GridSearchCV para Random Forest Regresión...')
start = time.time()
grid_results_r = grid_search_rf_regression(X_reg, y_reg, cv=5, random_state=42)
elapsed = time.time() - start

print(f'\\nTiempo: {elapsed:.2f}s')
print(f'Mejores parámetros: {grid_results_r["best_params"]}')
print(f'Mejor R²: {grid_results_r["best_score"]:.4f}')"""),
    cell_markdown('## 5.3 RandomizedSearchCV - SVM Clasificación'),
    cell_code("""from evaluacion_parcial_2_pcd.hyperparameter_tuning import random_search_svm_classification

print('Ejecutando RandomizedSearchCV para SVM Clasificación...')
start = time.time()
random_results_svm_c = random_search_svm_classification(X_class, y_class, cv=5, random_state=42, n_iter=20)
elapsed = time.time() - start

print(f'\\nTiempo: {elapsed:.2f}s')
print(f'Mejores parámetros: {random_results_svm_c["best_params"]}')
print(f'Mejor F1-Score: {random_results_svm_c["best_score"]:.4f}')"""),
    cell_markdown('## 5.4 RandomizedSearchCV - SVR Regresión'),
    cell_code("""from evaluacion_parcial_2_pcd.hyperparameter_tuning import random_search_svr_regression

print('Ejecutando RandomizedSearchCV para SVR Regresión...')
start = time.time()
random_results_svr = random_search_svr_regression(X_reg, y_reg, cv=5, random_state=42, n_iter=20)
elapsed = time.time() - start

print(f'\\nTiempo: {elapsed:.2f}s')
print(f'Mejores parámetros: {random_results_svr["best_params"]}')
print(f'Mejor R²: {random_results_svr["best_score"]:.4f}')"""),
    cell_markdown('## 5.5 Resumen de Optimización'),
    cell_code("""# Resumen
print('\\n' + '='*80)
print('RESUMEN - OPTIMIZACIÓN DE HIPERPARÁMETROS')
print('='*80)

summary = pd.DataFrame([
    {'Tarea': 'Clasificación', 'Algoritmo': 'Random Forest', 'Método': 'GridSearchCV', 
     'Métrica': 'F1-Score', 'Score': f'{grid_results_c["best_score"]:.4f}'},
    {'Tarea': 'Clasificación', 'Algoritmo': 'SVM', 'Método': 'RandomizedSearchCV', 
     'Métrica': 'F1-Score', 'Score': f'{random_results_svm_c["best_score"]:.4f}'},
    {'Tarea': 'Regresión', 'Algoritmo': 'Random Forest', 'Método': 'GridSearchCV', 
     'Métrica': 'R²', 'Score': f'{grid_results_r["best_score"]:.4f}'},
    {'Tarea': 'Regresión', 'Algoritmo': 'SVR', 'Método': 'RandomizedSearchCV', 
     'Métrica': 'R²', 'Score': f'{random_results_svr["best_score"]:.4f}'},
])

print(summary.to_string(index=False))
print('\\n✓ Optimización completada')"""),
]

nb5 = create_notebook(nb5_cells)

# ============================================================================
# GUARDAR TODOS LOS NOTEBOOKS
# ============================================================================
notebooks_dir = Path('notebooks')

files_to_save = [
    ('01_exploracion_limpieza_datos.ipynb', nb1),
    ('02_clasificacion_regresion.ipynb', nb2),
    ('03_tecnicas_no_supervisadas.ipynb', nb3),
    ('04_validacion_cruzada_metricas.ipynb', nb4),
    ('05_optimizacion_hiperparametros.ipynb', nb5),
]

for filename, notebook in files_to_save:
    filepath = notebooks_dir / filename
    with open(filepath, 'w') as f:
        json.dump(notebook, f, indent=2)
    print(f'✓ {filename} refactorizado')

print('\n' + '='*80)
print('✓ TODOS LOS NOTEBOOKS REFACTORIZADOS EXITOSAMENTE')
print('='*80)
print('Patrón utilizado: Kedro + Imports de módulos + Visualizaciones')
print('Próximo paso: ejecutar "kedro run" desde la raíz del proyecto')
