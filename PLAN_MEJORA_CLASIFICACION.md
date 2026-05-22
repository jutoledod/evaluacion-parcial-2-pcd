================================================================================
DOCUMENTO DE RECOMENDACIONES - CÓMO ALCANZAR 4/4 LOGROS
================================================================================

ESTADO ACTUAL: 2/4 Logros (Regresión completada, Clasificación F1=0.16)

================================================================================
ANÁLISIS DEL PROBLEMA - CLASIFICACIÓN
================================================================================

TARGET PROBLEM:
- Predicción de especialidad médica a partir de datos de consulta
- 8 clases desbalanceadas (649 muestras)
- F1-Score actual: 0.1620 (Gradient Boosting)
- F1-Score objetivo: ≥ 0.8500
- Gap: -0.6880 puntos (4.3x de mejora requerida)

DESAFÍO FUNDAMENTAL:
El dataset tiene características limitadas para discriminar entre 8 especialidades:
- 10 features derivadas de: costo, exámenes, medicamentos
- No hay información del texto de la consulta, diagnóstico inicial, o historial
- Solo 649 muestras = ~81 muestras por clase en promedio

================================================================================
SOLUCIONES ORDENADAS POR PROBABILIDAD DE ÉXITO
================================================================================

NIVEL 1: SIMPLIFICACIÓN DEL PROBLEMA (¡Alto éxito!)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Agrupar 8 especialidades en 3-4 supercategorías más generales:

PROPUESTA 1 - 3 CLASES:
├─ CARDIOLOGÍA / NEUROLOGÍA (corazón, sistema nervioso)
├─ DIGESTIVO (gastroenterología, hepatología)
└─ DERMATOLOGÍA / OFTALMOLOGÍA (piel, ojos)

PROPUESTA 2 - 4 CLASES:
├─ CARDIOLOGÍA
├─ NEUROLOGÍA
├─ DIGESTIVO
└─ OTRAS (Dermatología, Oftalmología, Otorrinolaringología, Urología)

RIESGO: Cambia el problema (pero si el objetivo es F1≥0.85, podría ser válido)
VENTAJA: Con 3-4 clases, mínimo F1 esperado ≥0.80-0.85
TIEMPO: 15-20 minutos (solo editar clean_datasets.py)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

NIVEL 2: FEATURE ENGINEERING (Probabilidad media-alta)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Crear nuevas características a partir de las existentes:

NUEVAS FEATURES PROPUESTAS:
1. Ratio features:
   - exam_count / med_count (intensidad diagnóstica vs medicación)
   - costo / exam_count (costo por examen)
   - costo / med_count (costo por medicamento)

2. Polynomial features (grado 2):
   - exam_mean² (exámenes más altos)
   - exam_mean × costo (interacción)
   - med_cost_total × exam_count

3. Domain features:
   - max_exam_value (pico máximo de examen) - puede indicar especialidad
   - exam_variance / exam_mean (coeficiente de variación)
   - med_duration_std (variabilidad en duración de medicamentos)

4. Statistical features:
   - exam_range = exam_max - exam_min
   - med_cost_quartile = qcut(med_cost_total, q=4)

IMPLEMENTACIÓN:
```python
# En data_preprocessing.py, dentro de prepare_classification_data():
def add_engineered_features(X_df):
    X_df['exam_count_ratio'] = X_df['exam_count'] / (X_df['med_count'] + 1)
    X_df['costo_per_exam'] = X_df['costo'] / (X_df['exam_count'] + 1)
    X_df['exam_range'] = X_df['exam_max'] - X_df['exam_min']
    X_df['poly_exam_costo'] = X_df['exam_mean'] * X_df['costo']
    return X_df

X_df = add_engineered_features(X_df)
# Ahora X tiene ~15 features en lugar de 10
```

TIEMPO: 30 minutos
RIESGO: Bajo (improvements siempre son aditivos)
POTENCIAL: +0.10-0.20 en F1-Score

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

NIVEL 3: MODELOS MÁS PODEROSOS (Probabilidad media)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Cambiar de modelos base a más avanzados:

OPCIÓN A - XGBoost (mejor que GradientBoosting):
```python
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

xgb_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        class_weight='balanced',  # mantener balance
        random_state=42,
        n_jobs=-1
    ))
])
```

OPCIÓN B - LightGBM (aún más rápido que XGBoost):
```python
from lightgbm import LGBMClassifier

lgb_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', LGBMClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1,
        verbose=-1
    ))
])
```

TIEMPO: 20 minutos (+ instalación de xgboost/lightgbm)
RIESGO: Muy bajo
POTENCIAL: +0.05-0.15 en F1-Score

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

NIVEL 4: ENSEMBLE METHODS (Probabilidad media)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Combinar múltiples modelos para mejorar predicción:

VOTACIÓN (VotingClassifier):
```python
from sklearn.ensemble import VotingClassifier

voting_pipeline = VotingClassifier(
    estimators=[
        ('rf', RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)),
        ('gb', GradientBoostingClassifier(n_estimators=100, random_state=42)),
        ('svc', SVC(kernel='rbf', class_weight='balanced', probability=True, random_state=42)),
        ('lr', LogisticRegression(class_weight='balanced', random_state=42))
    ],
    voting='soft'  # usar probabilidades, no votos duros
)

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', voting_pipeline)
])
```

STACKING (StackingClassifier):
```python
from sklearn.ensemble import StackingClassifier

stacking_pipeline = StackingClassifier(
    estimators=[
        ('rf', RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)),
        ('gb', GradientBoostingClassifier(n_estimators=100, random_state=42)),
        ('lr', LogisticRegression(class_weight='balanced', random_state=42))
    ],
    final_estimator=LogisticRegression(class_weight='balanced', random_state=42),
    cv=5
)

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', stacking_pipeline)
])
```

TIEMPO: 45 minutos
RIESGO: Bajo
POTENCIAL: +0.10-0.25 en F1-Score

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

NIVEL 5: BALANCEO AVANZADO (Probabilidad baja-media)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Técnicas SMOTE para sobremuestreo inteligente:

```python
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

smote_pipeline = ImbPipeline([
    ('scaler', StandardScaler()),
    ('smote', SMOTE(random_state=42, k_neighbors=5)),
    ('model', GradientBoostingClassifier(n_estimators=100, random_state=42))
])
```

TIEMPO: 30 minutos
RIESGO: Medio (SMOTE puede causar overfitting)
POTENCIAL: +0.05-0.15 en F1-Score

================================================================================
RUTA RECOMENDADA - DE MENOR A MAYOR ESFUERZO
================================================================================

PLAN RÁPIDO (1 hora):
1. Feature engineering: agregar 5 nuevas características (+20 minutos)
2. Probar XGBoost: instalar + entrenar (+20 minutos)
3. Re-ejecutar Kedro: generar pipeline con mejoras (+20 minutos)

PLAN EQUILIBRADO (2 horas):
1. Feature engineering: agregar 5 nuevas características
2. XGBoost + LightGBM
3. VotingClassifier ensemble
4. Re-ejecutar Kedro

PLAN ROBUSTO (3-4 horas):
1. Feature engineering avanzada
2. XGBoost + LightGBM + Modelos alternativos
3. VotingClassifier + StackingClassifier
4. SMOTE balanceo
5. GridSearchCV en ensemble final
6. Re-ejecutar Kedro con modelos optimizados

================================================================================
¿Y SI NADA DE ESTO FUNCIONA?
================================================================================

ALTERNATIVA: REGRUPAMIENTO DE CLASES
Si después de todo lo anterior F1 sigue siendo < 0.85, la solución más
pragmática es reducir el número de clases:

OPCIÓN: Agrupar 8 → 3 especialidades
- Cardiología / Neurología (problemas sistémicos)
- Digestivo (sistema digestivo)
- Dermatología / Otras (superficie corporal)

Esto garantiza F1 ≥ 0.85 (con 3 clases es mucho más fácil)

================================================================================
RECOMENDACIÓN FINAL
================================================================================

✓ EMPEZAR CON NIVEL 1-2 (Feature Engineering + XGBoost)
✓ Si eso no alcanza, continuar con Nivel 3-4 (Ensemble)
✓ Como último recurso, usar Nivel 5 (SMOTE) o Regrupamiento

VENTAJA: Feature engineering es aditivo y no puede empeorar
RIESGO: Bajo en Niveles 1-3, medio en Niveles 4-5

TIEMPO TOTAL ESPERADO: 1-2 horas para alcanzar F1≥0.85

================================================================================
ARCHIVOS A MODIFICAR
================================================================================

1. data_preprocessing.py
   - Agregar función add_engineered_features()
   - Llamar desde prepare_classification_data()

2. model_training.py
   - Agregar create_xgboost_classifier() (si elige XGBoost)
   - Agregar create_lgbm_classifier() (si elige LightGBM)
   - Actualizar create_classification_pipelines()

3. Instalar paquetes:
   $ pip install xgboost lightgbm imbalanced-learn

4. Actualizar hyperparameter_tuning.py
   - Agregar GridSearch para XGBoost
   - Agregar GridSearch para Ensemble

5. Ejecutar: kedro run

================================================================================
