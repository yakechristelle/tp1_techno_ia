import joblib
import pandas as pd
import yaml

# Chargement de la configuration
with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

model = joblib.load("models/model.pkl")

new_data = pd.read_csv("data/processed/clients_to_predict.csv")
predictions = model.predict(new_data)

print(predictions)
