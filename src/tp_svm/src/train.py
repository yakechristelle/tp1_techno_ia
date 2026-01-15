import pandas as pd
import yaml
import joblib
from sklearn.svm import SVC
import os

def load_config():
    with open("../config.yaml", "r") as f:
        return yaml.safe_load(f)

def main():
    config = load_config()
    
    X_train = pd.read_csv(config['data']['processed_train_x'])
    y_train = pd.read_csv(config['data']['processed_train_y']).values.ravel()
    
    model = SVC(
        kernel=config['model']['kernel'],
        C=config['model']['C'],
        gamma=config['model']['gamma'],
        probability=config['model']['probability'],
        random_state=42
    )
    
    model.fit(X_train, y_train)
    
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, config['paths']['model_path'])
    
    print(f"Modèle SVM entraîné et sauvegardé dans {config['paths']['model_path']}")

if __name__ == "__main__":
    main()