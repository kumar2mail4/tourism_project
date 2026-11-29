import os
import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/tourism.csv")

# Drop unnecessary columns (identifier and unnamed index columns)
df = df.drop(columns=["CustomerID"], errors="ignore")
df = df.loc[:, ~df.columns.str.startswith("Unnamed")]

# Clean inconsistent categories
df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})
df = df.drop_duplicates()

X = df.drop(columns="ProdTaken")
y = df["ProdTaken"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

os.makedirs("artifacts", exist_ok=True)
pd.concat([Xtr, ytr], axis=1).to_csv("artifacts/train.csv", index=False)
pd.concat([Xte, yte], axis=1).to_csv("artifacts/test.csv", index=False)
print("Train:", Xtr.shape, "Test:", Xte.shape)
