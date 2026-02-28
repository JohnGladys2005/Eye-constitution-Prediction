import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns   # only for pretty confusion‑matrix heat‑maps
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier

# ── 1. LOAD DATA ────────────────────────────────────────────────────────────────
df = pd.read_excel("combined_normalized_eye_data.xlsx")      # ← your file

X = df.drop(columns=["filename", "label"])
y = df["label"]

# ── 2. ENCODE TARGET ────────────────────────────────────────────────────────────
le = LabelEncoder()
y_enc = le.fit_transform(y)

# ── 3. TRAIN / TEST SPLIT (STRATIFIED) ─────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.20, random_state=42, stratify=y_enc
)

# ── 4. COLUMN TYPES & PREPROCESSOR ─────────────────────────────────────────────
numeric_cols      = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols  = [c for c in X.columns if c not in numeric_cols]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ],
    remainder="drop",
)

# ── 5. CLASSIFIERS ─────────────────────────────────────────────────────────────
base_models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, n_jobs=-1),
    "Decision Tree"      : DecisionTreeClassifier(),
    "Random Forest"      : RandomForestClassifier(n_jobs=-1),
    "SVM (RBF)"          : SVC(probability=True),
    "Naive Bayes"        : GaussianNB(),
    "KNN (k=5)"          : KNeighborsClassifier(),
    "Extra Trees"        : ExtraTreesClassifier(n_jobs=-1),
    "Gradient Boosting"  : GradientBoostingClassifier(),
    "XGBoost"            : XGBClassifier(
        objective="multi:softprob", use_label_encoder=False, eval_metric="mlogloss",
        n_estimators=300, learning_rate=0.05, n_jobs=-1
    ),
}

# ── 6. FIT & EVALUATE ──────────────────────────────────────────────────────────
results = []

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, clf in base_models.items():
    pipe = Pipeline(steps=[("prep", preprocessor), ("clf", clf)])

    # cross‑validation
    cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
    cv_mean, cv_std = cv_scores.mean(), cv_scores.std()

    # hold‑out evaluation
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred)

    print(f"\n── {name} ──")
    print(f"CV accuracy: {cv_mean:.3f} ± {cv_std:.3f}")
    print(f"Test accuracy: {test_acc:.3f}")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    # confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(4,3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=le.classes_, yticklabels=le.classes_)
    plt.title(f"{name} – Confusion Matrix")
    plt.ylabel("True label")
    plt.xlabel("Predicted")
    plt.show()

    results.append({"Model": name, "CV Mean": cv_mean, "CV Std": cv_std, "Test Acc": test_acc})

# ── 7. SUMMARY BAR CHART ───────────────────────────────────────────────────────
results_df = pd.DataFrame(results).sort_values(by="Test Acc", ascending=False)

plt.figure(figsize=(8,4))
plt.bar(results_df["Model"], results_df["Test Acc"])
plt.xticks(rotation=45, ha="right")
plt.ylabel("Hold‑out Accuracy")
plt.title("Model Comparison (sorted)")
plt.tight_layout()
plt.show()

print("\n=== Model Comparison Table ===")
display(results_df.reset_index(drop=True))