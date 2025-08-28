import pandas as pd, yaml, json, os, joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

with open("params.yaml") as f:
    params = yaml.safe_load(f)

df = pd.read_csv("data/interim/iris_clean.csv")
X = df.drop("species", axis=1)
y = df["species"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=params["train"]["test_size"], random_state=params["seed"]
)

model = RandomForestClassifier(
    n_estimators=params["train"]["n_estimators"],
    max_depth=params["train"]["max_depth"],
    random_state=params["seed"]
)
model.fit(X_train, y_train)
acc = accuracy_score(y_test, model.predict(X_test))

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/model.pkl")

os.makedirs("metrics", exist_ok=True)
with open("metrics/train.json", "w") as f:
    json.dump({"accuracy": acc}, f, indent=2)

print("[train] Accuracy:", acc)