import os, json
import joblib
import pandas as pd
import mlflow
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

train = pd.read_csv("artifacts/train.csv")
test = pd.read_csv("artifacts/test.csv")
Xtr, ytr = train.drop(columns="ProdTaken"), train["ProdTaken"]
Xte, yte = test.drop(columns="ProdTaken"), test["ProdTaken"]

cat = Xtr.select_dtypes(include="object").columns.tolist()
num = [c for c in Xtr.columns if c not in cat]

pre = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), num),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
])
pipe = Pipeline([("pre", pre),
                 ("clf", RandomForestClassifier(random_state=42, class_weight="balanced"))])

grid = {
    "clf__n_estimators": [100, 200, 300],
    "clf__max_depth": [10, 20, None],
    "clf__min_samples_split": [2, 5],
}

mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("tourism-wellness")

with mlflow.start_run():
    gs = GridSearchCV(pipe, grid, cv=5, scoring="f1", n_jobs=-1)
    gs.fit(Xtr, ytr)

    # Log every tuned parameter combination
    for i, p in enumerate(gs.cv_results_["params"]):
        with mlflow.start_run(nested=True, run_name=f"combo_{i}"):
            mlflow.log_params(p)
            mlflow.log_metric("cv_f1", gs.cv_results_["mean_test_score"][i])

    best = gs.best_estimator_
    pred = best.predict(Xte)
    proba = best.predict_proba(Xte)[:, 1]
    metrics = {
        "accuracy": accuracy_score(yte, pred),
        "precision": precision_score(yte, pred),
        "recall": recall_score(yte, pred),
        "f1": f1_score(yte, pred),
        "roc_auc": roc_auc_score(yte, proba),
    }
    mlflow.log_params(gs.best_params_)
    mlflow.log_metrics(metrics)
    print("Best params:", gs.best_params_)
    print(json.dumps(metrics, indent=2))

os.makedirs("models", exist_ok=True)
joblib.dump(best, "models/best_model.joblib")
