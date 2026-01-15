import pandas as pd
import yaml
import joblib
import os
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer

def load_config():
    with open("../config.yaml", "r") as f:
        return yaml.safe_load(f)

def main():
    config = load_config()
    
    # Chargement des données d'entraînement
    df = pd.read_csv(config['data']['raw_train_path'])
    
    y = df[config['preprocess']['target_column']]
    X = df.drop(columns=[config['preprocess']['target_column']])
    
    # Scaling des features numériques
    preprocessor = ColumnTransformer(
        transformers=[('num', StandardScaler(), config['preprocess']['numeric_features'])],
        remainder='passthrough'
    )
    
    X_processed = preprocessor.fit_transform(X)
    
    # Création du dossier processed
    os.makedirs("data/processed", exist_ok=True)
    
    # Sauvegarde
    pd.DataFrame(X_processed).to_csv(config['data']['processed_train_x'], index=False)
    pd.Series(y).to_csv(config['data']['processed_train_y'], index=False)
    
    # Sauvegarde du preprocessor pour la prédiction
    os.makedirs("models", exist_ok=True)
    joblib.dump(preprocessor, "models/preprocessor.joblib")
    
    print("Préprocessing terminé.")
    print("Fichiers créés :")
    print("  - data/processed/X_train.csv")
    print("  - data/processed/y_train.csv")
    print("  - models/preprocessor.joblib")

if __name__ == "__main__":
    main()