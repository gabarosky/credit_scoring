# Scoring de Crédito Desplegable: De la Interpretabilidad a la Simulación de Políticas

## 1. Problema de Negocio

La originación de créditos requiere un equilibrio constante entre **volumen y riesgo**. Aprobar a un cliente que caerá en impago (falso negativo) genera una pérdida directa, mientras que rechazar a un buen pagador (falso positivo) representa un costo de oportunidad. Para mitigar esto, las entidades financieras utilizan sistemas de *credit scoring* que asignan una probabilidad de impago (PD).

El objetivo de este proyecto es construir un motor de decisión que no solo prediga el riesgo, sino que traduzca esa probabilidad a **impacto financiero (Pérdida Esperada)**. Utilizando datos de clientes con y sin historial de morosidad, se implementó un modelo de Machine Learning (LightGBM) optimizado para emitir **probabilidades calibradas**.

El proyecto aborda el problema desde tres frentes:
1. **Política de originación:** Simulación de Pérdida Esperada (EL = PD × LGD × EAD) y definición de umbrales de aprobación.
2. **Explicabilidad y Auditoría:** Análisis de la decisión del modelo mediante SHAP.
3. **Despliegue (MLOps):** Serialización de artefactos y preparación del entorno para aplicaciones de negocio. *(Nota: La App de Streamlit y el tablero de Power BI se encuentran actualmente en desarrollo. Ver Sección 8).*

## 2. Validación Externa y Leaderboard

Se utilizó el dataset público **"Give Me Some Credit"** (Kaggle). Para garantizar que el pipeline no sufre de *data leakage*, el modelo fue evaluado en el test set original de la competencia.

| Métrica | AUC |
| :--- | :--- |
| Validación Cruzada Local (5-fold) | 0.8661 |
| Kaggle Public Leaderboard (30% datos) | 0.8620 |
| **Kaggle Private Leaderboard (70% datos)** | **0.86847** |

La consistencia entre la validación local y el leaderboard privado confirma la ausencia de sobreajuste. Esta puntuación sería suficiente para un Top 34 en la competencia de Kaggle con un único modelo LightGBM calibrado y explicable, priorizando la utilidad de negocio sobre el ranking bruto.

## 3. Metodología y Selección del Modelo

El proceso de modelado se dividió en dos etapas: un *benchmark* inicial para elegir la familia de modelos más prometedora, y un *tuning* fino sobre el ganador. Dado que el dataset presenta un desbalance de clases (6.68% de impagos), se priorizó el **PR-AUC** (Precision-Recall AUC) sobre el AUC tradicional, ya que mide mejor la concentración de riesgo en la cola alta.

### 3.1. Benchmark inicial (Modelos con parámetros por defecto)
Se evaluaron tres familias de modelos utilizando su configuración estándar (sin tuning manual) para medir su capacidad estructural de captar el riesgo:

| Modelo (Defaults) | AUC | PR-AUC | Brier Score |
| :--- | :--- | :--- | :--- |
| Regresión Logística | 0.8539 | 0.3815 | 0.0508 |
| Random Forest | 0.8615 | 0.3974 | 0.0492 |
| **LightGBM Baseline** | **0.8645** | **0.3990** | **0.0491** |


**Decisión:** LightGBM demostró ser la familia ganadora, superando al baseline regulatorio (Logit) en capacidad discriminativa (AUC +0.011, PR-AUC +0.017). Se descartó el uso de técnicas de balanceo (SMOTE y `scale_pos_weight`) porque distorsionaban severamente el Brier Score (calibración) sin mejoras significativas en PR-AUC.

### 3.2. Tuning y Modelo Final
Sobre el ganador (LightGBM), se ejecutó un `RandomizedSearchCV` (12 combinaciones, 5-fold CV) optimizando directamente el PR-AUC. Los hiperparámetros óptimos incluyeron `learning_rate=0.01`, `n_estimators=500` y regularización L2 (`reg_lambda=1.0`).

| Modelo | AUC | PR-AUC | Brier Score | Decisión |
| :--- | :--- | :--- | :--- | :--- |
| LightGBM Baseline | 0.8643 | 0.3983 | 0.0491 | Descartado |
| **LightGBM Tuneado** | **0.8661** | **0.4045** | **0.0488** | **Elegido** |

**Nota sobre calibración:** A pesar del tuning, el modelo final no requirió calibración post-hoc (Platt/Isotonic). Su `Expected Calibration Error (ECE)` fue de **0.0010**, indicando que las probabilidades emitidas son reales y aptas para el cálculo de Expected Loss.


## 4. Lógica de Negocio: Pérdida Esperada (Expected Loss)

El umbral de aprobación se fijó mediante la fórmula prudencial de Basilea: `EL = PD × LGD × EAD`.
*   **LGD:** Asumido en 60%.
*   **EAD:** Reportado como porcentaje del préstamo.
*   **Política elegida:** Maximizar aprobación sujeto a `bad_rate ≤ 5.0%`.

**Threshold final:** `0.4053`.
*   **Tasa de aprobación:** 96.59%.
*   **Bad rate de la cartera:** 5.00%.
*   **EL rate (Break-even):** 3.00% del monto prestado.

*(El notebook exporta `policy_curve.csv`, permitiendo simular otros apetitos de riesgo).*

## 5. Explicabilidad con SHAP

Para garantizar la auditabilidad del modelo, se utilizó SHAP (SHapley Additive exPlanations).

**Importancia Global:**
Las variables más influyentes son el uso del cupo de tarjeta (`revolving_utilization`), atrasos históricos (`total_past_due`) y la edad (`age`). 

<p align="center">
  <img src="https://raw.githubusercontent.com/gabarosky/credit_scoring/main/assets/shap_summary.png" alt="SHAP Summary" width="800">
</p>


**Explicabilidad Local (Waterfall):**
El modelo permite explicar por qué un cliente específico fue aprobado o rechazado, mostrando la contribución exacta de cada variable a su score final.

<p align="center">
  <img src="https://raw.githubusercontent.com/gabarosky/credit_scoring/main/assets/shap_waterfall.png" alt="SHAP Waterfall" width="800">
</p>

## 6. Estructura del Repositorio

```text
credit-scoring-project/
│
├── assets/                # Imágenes y gráficos para el README
│   ├── shap_summary.png
│   └── shap_waterfall.png
│
├── data/                  # Datos crudos y base DuckDB (gitignoreados)
│
├── notebooks/             # Jupyter Notebooks (EDA, Feature Eng, Modelado)
│   ├── 01_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_modeling_shap.ipynb
│
├── src/                   # Código modular en Python
│   ├── __init__.py
│   ├── data_prep.py       # Limpieza e imputación
│   ├── features.py        # Creación de variables (DTI, flags, etc.)
│   ├── train.py           # Entrenamiento y registro en MLflow
│   └── predict.py         # Inferencia batch (ej. Kaggle submission)
│
├── app/                   # Aplicación de Streamlit (En desarrollo)
│   └── app.py
│
├── models/                # Artefactos del modelo
│   ├── model.pkl          # (gitignoreado por tamaño)
│   ├── explainer.pkl      # (gitignoreado por tamaño)
│   ├── feature_list.pkl   # (gitignoreado por tamaño)
│   ├── metadata.json      
│   └── policy_curve.csv   
│
├── setup.py
├── mlruns/                # Tracking local de MLflow (gitignoreado)
├── .gitignore
├── requirements.txt
└── README.md
```

## 7. Cómo ejecutar el proyecto localmente

### 1. Instalar dependencias:
```bash
pip install -r requirements.txt
```

###2. Instalar el proyecto en modo editable (para reconocer el módulo `src/`):
```bash
pip install -e 
```

### 3. Ver la interfaz de MLflow (historial de experimentos):

```bash
mlflow ui
```
### 4. Generar predicciones batch (ej. para Kaggle):

```bash
python -m src.predict
```
## 8. Roadmap (Próximos pasos)

Este proyecto está en proceso. Las siguientes funcionalidades están actualmente en desarrollo:

- 🚧 **Aplicación Web (Streamlit):** Interfaz interactiva para que analistas de riesgo ingresen los datos de un cliente, obtengan su probabilidad de impago y visualicen el gráfico SHAP explicativo en tiempo real.
- 🚧 **Simulador de Políticas (Power BI)**: Tablero interactivo alimentado por policy_curve.csv para que la gerencia de riesgo ajuste el apetito de riesgo (ej: bad_rate ≤ 3%) y vea el impacto inmediato en la tasa de aprobación y la Pérdida Esperada.
