import pandas as pd
import yaml

# Chargement des configurations
with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)
    
def load_and_clean_data(path):
    df = pd.read_csv(path)
    df = df.dropna()
    return df
