# src/predict.py
import pandas as pd
import joblib
from pathlib import Path
from src.features import build_features, get_feature_columns

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

def load_model():
    """Carga el pipeline entrenado (imputer + LGBM)."""
    return joblib.load(MODELS_DIR / "model.pkl")

def predict_batch(df_raw: pd.DataFrame, model=None) -> pd.Series:
    """Recibe un DataFrame crudo, hace feature engineering y devuelve probabilidades."""
    if model is None:
        model = load_model()
    
    # 1. Aplicar el mismo feature engineering que en entrenamiento
    # (Asegurate de que build_features pueda recibir un df y no solo leer de la DB)
    df_features = build_features(df_raw) 
    
    # 2. Filtrar y ordenar las columnas exactas
    FEATURES = get_feature_columns()
    X = df_features[FEATURES]
    
    # 3. Predecir
    probs = model.predict_proba(X)[:, 1]
    return pd.Series(probs, index=X.index)

def generate_kaggle_submission(test_path: Path, out_path: Path):
    """Genera el CSV para subir a Kaggle."""
    # Asumiendo que el CSV de test de Kaggle tiene una columna 'Id' o similar
    df_test = pd.read_csv(test_path)
    
    probs = predict_batch(df_test)
    
    # Kaggle para esta competencia pide 'Id' y 'Probability'
    submission = pd.DataFrame({
        "Id": df_test.index + 1,  # Ajustá esto según cómo venga el Id en el CSV
        "Probability": probs
    })
    
    submission.to_csv(out_path, index=False)
    print(f"✅ Archivo generado en {out_path}")

if __name__ == "__main__":
    TEST_PATH = ROOT / "data" / "raw" / "cs-test.csv"
    OUT_PATH = ROOT / "data" / "submission_kaggle.csv"
    
    generate_kaggle_submission(TEST_PATH, OUT_PATH)