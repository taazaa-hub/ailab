from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

folder = Path(__file__).parent

df = pd.read_csv(folder / "titanic.csv")
print("Өгөгдлийн хэмжээ:", df.shape)
print("\nДутуу утга:")
print(df.isna().sum()[lambda s: s > 0])
print(f"\nАмьд үлдсэн хувь: {df['Survived'].mean():.1%}")
print("\nХүйсээр:", df.groupby("Sex")["Survived"].mean().round(3).to_dict())
print("Зэрэглэлээр:", df.groupby("Pclass")["Survived"].mean().round(3).to_dict())

df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

numeric = ["Age", "Fare", "FamilySize", "IsAlone"]
categorical = ["Pclass", "Sex", "Embarked"]

X = df[numeric + categorical]
y = df["Survived"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

preprocess = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
])

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=3, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rows = []
fitted = {}
for name, model in models.items():
    pipeline = Pipeline([("preprocess", preprocess), ("model", model)])
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv)
    pipeline.fit(X_train, y_train)
    prediction = pipeline.predict(X_test)
    fitted[name] = pipeline
    rows.append({
        "model": name,
        "cv_accuracy": cv_scores.mean(),
        "accuracy": accuracy_score(y_test, prediction),
        "precision": precision_score(y_test, prediction),
        "recall": recall_score(y_test, prediction),
        "f1": f1_score(y_test, prediction),
    })

results = pd.DataFrame(rows).set_index("model")
print("\nЗагваруудын харьцуулалт:")
print(results.round(3).to_string())

best_name = results["cv_accuracy"].idxmax()
best = fitted[best_name]
print(f"\nCross-validation-аар сонгосон загвар: {best_name}")
print(classification_report(y_test, best.predict(X_test), target_names=["Нас барсан", "Амьд үлдсэн"]))

joblib.dump(best, folder / "titanic_model.joblib")

fig, axes = plt.subplots(1, 3, figsize=(17, 5))
sns.barplot(data=df, x="Pclass", y="Survived", hue="Sex", errorbar=None, ax=axes[0])
axes[0].set_title("Амьд үлдсэн хувь: зэрэглэл ба хүйс")
axes[0].set_ylabel("Амьд үлдсэн хувь")
results[["accuracy", "precision", "recall", "f1"]].plot.bar(ax=axes[1], rot=0)
axes[1].set_title("Загваруудын үр дүн (тест)")
axes[1].set_xlabel("")
axes[1].set_ylim(0, 1.15)
axes[1].legend(ncol=4, loc="upper center")
ConfusionMatrixDisplay.from_estimator(best, X_test, y_test, display_labels=["Нас барсан", "Амьд үлдсэн"],
                                      cmap="Blues", ax=axes[2], colorbar=False)
axes[2].set_title(f"Confusion matrix: {best_name}")
fig.tight_layout()
fig.savefig(folder / "bd2_1_titanic.png", dpi=120)
plt.show()
