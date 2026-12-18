import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris, load_diabetes
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import (accuracy_score, confusion_matrix, classification_report,
                             ConfusionMatrixDisplay, mean_squared_error, mean_absolute_error, r2_score,
                             adjusted_rand_score)
np.random.seed(42)
plt.rcParams['figure.figsize'] = (7, 4)

iris = load_iris(as_frame=True)
df = iris.frame
df['species'] = df['target'].map(dict(enumerate(iris.target_names)))
print(df.shape)
print(df.head().to_string())

print(df.describe().round(2))
print("\nАнгийн тархалт:\n", df['species'].value_counts())
print("\nДутуу утга:", df.isna().sum().sum())

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for name, g in df.groupby('species'):
    axes[0].scatter(g['sepal length (cm)'], g['sepal width (cm)'], label=name, alpha=.7)
    axes[1].scatter(g['petal length (cm)'], g['petal width (cm)'], label=name, alpha=.7)
axes[0].set_xlabel('sepal length'); axes[0].set_ylabel('sepal width')
axes[1].set_xlabel('petal length'); axes[1].set_ylabel('petal width')
axes[0].legend(); plt.suptitle('Iris өгөгдлийн тархалт'); plt.tight_layout(); plt.show()

X = df[iris.feature_names].values
y = df['target'].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
scaler = StandardScaler().fit(X_train)
X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)
print("Train:", X_train.shape, " Test:", X_test.shape)
print("Стандартчилсны дараах дундаж:", X_train_s.mean(0).round(3), " std:", X_train_s.std(0).round(3))

models = {
    'k-NN (k=5)': KNeighborsClassifier(n_neighbors=5),
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(max_depth=3, random_state=42),
}
results = []
for name, m in models.items():
    m.fit(X_train_s, y_train)
    acc = accuracy_score(y_test, m.predict(X_test_s))
    cv = cross_val_score(m, scaler.transform(X), y, cv=5)
    results.append([name, acc, cv.mean(), cv.std()])
res = pd.DataFrame(results, columns=['Загвар', 'Test accuracy', 'CV дундаж', 'CV std'])
print(res.round(3).to_string())

best = models['Logistic Regression']
y_pred = best.predict(X_test_s)
print(classification_report(y_test, y_pred, target_names=iris.target_names))
ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred), display_labels=iris.target_names).plot(cmap='Blues')
plt.title('Logistic Regression — Confusion matrix'); plt.show()

dia = load_diabetes()
Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(dia.data, dia.target, test_size=0.2, random_state=42)
lr = LinearRegression().fit(Xd_tr, yd_tr)
yd_pred = lr.predict(Xd_te)
print(f"MSE  = {mean_squared_error(yd_te, yd_pred):.1f}")
print(f"RMSE = {np.sqrt(mean_squared_error(yd_te, yd_pred)):.1f}")
print(f"MAE  = {mean_absolute_error(yd_te, yd_pred):.1f}")
print(f"R²   = {r2_score(yd_te, yd_pred):.3f}")
plt.scatter(yd_te, yd_pred, alpha=.6); plt.plot([25, 350], [25, 350], 'r--')
plt.xlabel('Бодит утга'); plt.ylabel('Таамагласан'); plt.title('Linear regression: бодит vs таамаг'); plt.show()

coef = pd.Series(lr.coef_, index=dia.feature_names).sort_values()
coef.plot.barh(); plt.title('Шинж чанар бүрийн коэффициент'); plt.show()

km = KMeans(n_clusters=3, n_init=10, random_state=42).fit(scaler.transform(X))
print("Adjusted Rand Index (бодит ангитай таарц):", round(adjusted_rand_score(y, km.labels_), 3))
print(pd.crosstab(df['species'], km.labels_, colnames=['кластер']))
plt.scatter(X[:, 2], X[:, 3], c=km.labels_, cmap='viridis', alpha=.7)
plt.xlabel('petal length'); plt.ylabel('petal width'); plt.title('K-means кластерууд (шошгогүй)'); plt.show()

ks = range(1, 41)
tr_acc, te_acc = [], []
Xn = X[:, :2]
Xn_tr, Xn_te, yn_tr, yn_te = train_test_split(Xn, y, test_size=0.3, random_state=1, stratify=y)
for k in ks:
    m = KNeighborsClassifier(n_neighbors=k).fit(Xn_tr, yn_tr)
    tr_acc.append(m.score(Xn_tr, yn_tr)); te_acc.append(m.score(Xn_te, yn_te))
plt.plot(ks, tr_acc, label='train'); plt.plot(ks, te_acc, label='test')
plt.xlabel('k'); plt.ylabel('accuracy'); plt.legend(); plt.title('k-NN: k-ийн нөлөө'); plt.show()
print("Хамгийн сайн k:", ks[int(np.argmax(te_acc))], " test acc:", round(max(te_acc), 3))

rng = np.random.RandomState(0)
x = np.sort(rng.uniform(0, 1, 40)); yy = np.sin(2 * np.pi * x) + rng.normal(0, .25, 40)
x_te = np.sort(rng.uniform(0, 1, 200)); yy_te = np.sin(2 * np.pi * x_te) + rng.normal(0, .25, 200)
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
for ax, d in zip(axes, [1, 4, 15]):
    p = make_pipeline(PolynomialFeatures(d), LinearRegression()).fit(x[:, None], yy)
    grid = np.linspace(0, 1, 300)
    ax.scatter(x, yy, s=12); ax.plot(grid, p.predict(grid[:, None]), 'r'); ax.set_ylim(-2, 2)
    ax.set_title(f"зэрэг={d}  train MSE={mean_squared_error(yy, p.predict(x[:, None])):.3f}  test MSE={mean_squared_error(yy_te, p.predict(x_te[:, None])):.3f}", fontsize=9)
plt.tight_layout(); plt.show()
