import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score

# 1. Load public dataset
data = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
)

# 2. Preprocessing + Model pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000, random_state=42)),
])

# 3. Train
pipeline.fit(X_train, y_train)

# 4. Evaluate
preds = pipeline.predict(X_test)
probs = pipeline.predict_proba(X_test)[:, 1]
print(classification_report(y_test, preds, target_names=data.target_names))
print(f"ROC-AUC: {roc_auc_score(y_test, probs):.4f}")

# 5. Save pipeline
joblib.dump(pipeline, "model.joblib")
print("Saved pipeline to model.joblib")