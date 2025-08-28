import pandas as pd, os
os.makedirs("data/interim", exist_ok=True)
df = pd.read_csv("data/raw/iris.csv").dropna()
df.to_csv("data/interim/iris_clean.csv", index=False)
print("[prepare] Guardado data/interim/iris_clean.csv")