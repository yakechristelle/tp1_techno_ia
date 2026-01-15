import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from preprocess import load_and_clean_data
import yaml

# Chargement de la configuration
with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)

data = load_and_clean_data(config["data"]["train_path"])
X = data.drop("churn", axis=1)
y = data["churn"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)

joblib.dump(model, "models/model.pkl")
