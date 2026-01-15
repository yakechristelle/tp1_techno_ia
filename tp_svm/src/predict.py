import pandas as pd
import yaml
import joblib
import os

def load_config():
    with open("../config.yaml", "r") as f:
        return yaml.safe_load(f)

def main():
    config = load_config()
    
    # Chargement des données à prédire
    df_predict = pd.read_csv(config['data']['raw_predict_path'])
    
    # Application du même preprocessing
    preprocessor = joblib.load("models/preprocessor.joblib")
    X_predict = preprocessor.transform(df_predict)
    
    # Prédiction
    model = joblib.load(config['paths']['model_path'])
    predictions = model.predict(X_predict)
    probabilities = model.predict_proba(X_predict)[:, 1]
    
    # Résultats
    results = df_predict.copy()
    results['prediction_defaut'] = predictions
    results['probabilite_defaut'] = probabilities.round(4)
    
    os.makedirs("data/processed", exist_ok=True)
    results.to_csv(config['data']['predictions_path'], index=False)
    
    print("Prédictions terminées !")
    print("Fichier créé : data/processed/predictions.csv")
    print("\nVoici les prédictions :")
    print(results)

if __name__ == "__main__":
    main()