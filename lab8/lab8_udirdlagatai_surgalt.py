import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import (train_test_split, GridSearchCV, RandomizedSearchCV,
                                     cross_val_score, StratifiedKFold, learning_curve)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, MinMaxScaler, FunctionTransformer
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (mean_squared_error, r2_score, classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, accuracy_score, f1_score, roc_auc_score, RocCurveDisplay)
from xgboost import XGBClassifier
from scipy.stats import randint
import warnings; warnings.filterwarnings('ignore')
RS = 42
plt.rcParams['figure.figsize'] = (7, 4)

boston = pd.read_csv('https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv')
boston = boston.rename(columns={'medv': 'PRICE'})
boston.columns = [c.upper() if c != 'PRICE' else c for c in boston.columns]
print(boston.shape); print(boston.head().to_string())

X = boston.drop('PRICE', axis=1)
y = boston['PRICE']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Mean Squared Error: {mse:.3f}")
print(f"R² (бүх 13 шинж):   {r2:.3f}")

corr = boston.corr()['PRICE'].drop('PRICE').sort_values(key=abs, ascending=False)
print(corr.round(3))
corr.plot.barh(); plt.title('PRICE-тэй корреляц'); plt.show()

def eval_lr(cols, transform=None, name=''):
    Xtr, Xte = X_train[cols].copy(), X_test[cols].copy()
    ytr = y_train
    if transform == 'log':
        ytr = np.log(y_train)
    m = LinearRegression().fit(Xtr, ytr)
    p = m.predict(Xte)
    if transform == 'log':
        p = np.exp(p)
    return [name, len(cols), mean_squared_error(y_test, p), r2_score(y_test, p)]

top5 = list(corr.index[:5])
rows = [eval_lr(list(X.columns), name='Бүх шинж'),
        eval_lr(top5, name='Top-5 корреляц'),
        eval_lr(['LSTAT', 'RM'], name='LSTAT + RM')]
for d in (X_train, X_test):
    d['LOG_LSTAT'] = np.log(d['LSTAT']); d['RM2'] = d['RM'] ** 2
eng = [c for c in X.columns if c != 'LSTAT'] + ['LOG_LSTAT', 'RM2']
rows.append(eval_lr(eng, name='Feature engineering (log LSTAT, RM²)'))
rows.append(eval_lr(eng, transform='log', name='FE + log(PRICE)'))
print(pd.DataFrame(rows, columns=['Хувилбар', 'Шинжийн тоо', 'MSE', 'R²']).round(3).to_string())

url = 'https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv'
titanic = pd.read_csv(url)
data = titanic[['Pclass', 'Sex', 'Age', 'Survived']].dropna().copy()
data['Sex'] = data['Sex'].map({'male': 0, 'female': 1})
X = data[['Pclass', 'Sex', 'Age']]
y = data['Survived']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

tree = DecisionTreeClassifier(max_depth=3)
tree.fit(X_train, y_train)
y_pred = tree.predict(X_test)
print(classification_report(y_test, y_pred))

depths = range(1, 16)
tr, te, cv = [], [], []
for d in depths:
    t = DecisionTreeClassifier(max_depth=d, random_state=RS).fit(X_train, y_train)
    tr.append(t.score(X_train, y_train)); te.append(t.score(X_test, y_test))
    cv.append(cross_val_score(DecisionTreeClassifier(max_depth=d, random_state=RS), X_train, y_train, cv=5).mean())
plt.plot(depths, tr, 'o-', label='train'); plt.plot(depths, te, 's-', label='test'); plt.plot(depths, cv, '^-', label='5-fold CV')
plt.xlabel('max_depth'); plt.ylabel('accuracy'); plt.legend(); plt.title('Модны гүний нөлөө'); plt.show()

full = titanic.copy()
full['Sex'] = full['Sex'].map({'male': 0, 'female': 1})
full['Age'] = full['Age'].fillna(full['Age'].median())
full['Embarked'] = full['Embarked'].fillna('S').map({'S': 0, 'C': 1, 'Q': 2})
full['FamilySize'] = full['SibSp'] + full['Parch'] + 1
feats = ['Pclass', 'Sex', 'Age', 'Fare', 'SibSp', 'Parch', 'Embarked', 'FamilySize']
Xf, yf = full[feats], full['Survived']
Xf_train, Xf_test, yf_train, yf_test = train_test_split(Xf, yf, test_size=0.2, random_state=42, stratify=yf)

params = {'max_depth': [2, 3, 4, 5, 6, 8, None], 'min_samples_leaf': [1, 5, 10, 20], 'criterion': ['gini', 'entropy']}
gs_tree = GridSearchCV(DecisionTreeClassifier(random_state=RS), params, cv=5, scoring='accuracy').fit(Xf_train, yf_train)
best_tree = gs_tree.best_estimator_
print("Шилдэг параметр:", gs_tree.best_params_)
print(f"Анхны мод (3 шинж, depth=3) test acc: {accuracy_score(y_test, tree.predict(X_test)):.3f}")
print(f"Сайжруулсан мод (8 шинж) test acc:     {best_tree.score(Xf_test, yf_test):.3f}")
print(classification_report(yf_test, best_tree.predict(Xf_test)))

imp = pd.Series(best_tree.feature_importances_, index=feats).sort_values()
imp.plot.barh(color='teal'); plt.title('Decision Tree — feature importance'); plt.show()
plt.figure(figsize=(16, 6))
plot_tree(DecisionTreeClassifier(max_depth=3, random_state=RS).fit(Xf_train, yf_train), feature_names=feats,
          class_names=['Нас барсан', 'Амьд үлдсэн'], filled=True, fontsize=8)
plt.show()

corr_m = Xf.assign(Survived=yf).corr()
plt.figure(figsize=(7, 6)); plt.imshow(corr_m, cmap='coolwarm', vmin=-1, vmax=1); plt.colorbar()
plt.xticks(range(len(corr_m)), corr_m.columns, rotation=60); plt.yticks(range(len(corr_m)), corr_m.columns)
for i in range(len(corr_m)):
    for j in range(len(corr_m)):
        plt.text(j, i, f"{corr_m.iloc[i, j]:.2f}", ha='center', va='center', fontsize=7)
plt.title('Корреляцийн матриц'); plt.tight_layout(); plt.show()
print("Survived-тэй корреляц:\n", corr_m['Survived'].drop('Survived').sort_values(key=abs).round(3))

reduced = ['Pclass', 'Sex', 'Age', 'Fare', 'Embarked', 'FamilySize']
lr_clf = lambda: LogisticRegression(max_iter=2000)
cvk = StratifiedKFold(5, shuffle=True, random_state=RS)
print("Бүх 8 шинж  :", cross_val_score(make_pipeline(StandardScaler(), lr_clf()), Xf, yf, cv=cvk).mean().round(4))
print("Багасгасан 6:", cross_val_score(make_pipeline(StandardScaler(), lr_clf()), Xf[reduced], yf, cv=cvk).mean().round(4))

log_tf = FunctionTransformer(np.log1p)
strategies = {
    'Масштаблахгүй': make_pipeline(lr_clf()),
    'Standardization': make_pipeline(StandardScaler(), lr_clf()),
    'Normalization (MinMax)': make_pipeline(MinMaxScaler(), lr_clf()),
    'Log + Standardization': make_pipeline(log_tf, StandardScaler(), lr_clf()),
}
for n, p in strategies.items():
    print(f"{n:25s} CV acc = {cross_val_score(p, Xf[reduced], yf, cv=cvk).mean():.4f}")
fig, ax = plt.subplots(1, 2, figsize=(10, 3))
ax[0].hist(full['Fare'], bins=40); ax[0].set_title('Fare (анхны)')
ax[1].hist(np.log1p(full['Fare']), bins=40); ax[1].set_title('log(1+Fare)'); plt.show()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(Xf[reduced])
pca_full = PCA().fit(X_scaled)
plt.plot(range(1, len(reduced) + 1), np.cumsum(pca_full.explained_variance_ratio_), 'o-')
plt.axhline(0.9, ls='--', c='r'); plt.xlabel('Компонентын тоо'); plt.ylabel('Хуримтлагдсан тайлбарласан вариац')
plt.title('PCA — explained variance'); plt.show()

pca = PCA(n_components=3)
X_pca = pca.fit_transform(X_scaled)
print("3 компонентын тайлбарласан вариац:", pca.explained_variance_ratio_.round(3), "нийт", pca.explained_variance_ratio_.sum().round(3))

rows = []
for k in [2, 3, 4, 5, 6]:
    for name, clf in [('LogReg', lr_clf()), ('RandomForest', RandomForestClassifier(200, max_depth=6, random_state=RS))]:
        pipe = make_pipeline(StandardScaler(), PCA(n_components=k), clf)
        rows.append([name, k, cross_val_score(pipe, Xf[reduced], yf, cv=cvk).mean()])
for name, clf in [('LogReg', lr_clf()), ('RandomForest', RandomForestClassifier(200, max_depth=6, random_state=RS))]:
    rows.append([name, 'PCA-гүй (6 шинж)', cross_val_score(make_pipeline(StandardScaler(), clf), Xf[reduced], yf, cv=cvk).mean()])
print(pd.DataFrame(rows, columns=['Загвар', 'PCA компонент', 'CV accuracy']).pivot(index='PCA компонент', columns='Загвар', values='CV accuracy').round(4).to_string())

X_train, X_test, y_train, y_test = Xf_train[reduced], Xf_test[reduced], yf_train, yf_test

param_grid = {'n_estimators': [100, 150, 200], 'max_depth': [4, 6, 10, 20, None], 'min_samples_leaf': [1, 3, 5]}
grid_search = GridSearchCV(RandomForestClassifier(random_state=RS), param_grid, cv=5, scoring='accuracy', n_jobs=-1)
grid_search.fit(X_train, y_train)
print("Grid Search best parameters:", grid_search.best_params_, " CV acc:", round(grid_search.best_score_, 4))

param_dist = {'n_estimators': randint(50, 400), 'max_depth': [3, 4, 5, 6, 8, 10, 15, None],
              'min_samples_leaf': randint(1, 10), 'max_features': ['sqrt', 'log2', None]}
rand_search = RandomizedSearchCV(RandomForestClassifier(random_state=RS), param_dist, n_iter=40, cv=5,
                                 scoring='accuracy', random_state=RS, n_jobs=-1).fit(X_train, y_train)
print("Random Search best parameters:", rand_search.best_params_, " CV acc:", round(rand_search.best_score_, 4))

res = pd.DataFrame(grid_search.cv_results_)
pv = res.pivot_table(index='param_max_depth', columns='param_min_samples_leaf', values='mean_test_score', aggfunc='max')
print("Grid Search: max_depth × min_samples_leaf (n_estimators-ийн хамгийн сайн нь)"); print(pv.round(4))

best_rf = grid_search.best_estimator_
scores = cross_val_score(best_rf, X_train, y_train, cv=StratifiedKFold(10, shuffle=True, random_state=RS))
print(f"\n10-fold CV: {scores.mean():.4f} ± {scores.std():.4f}  (min {scores.min():.3f}, max {scores.max():.3f})")

def report(name, m):
    p = m.predict(X_test); pr = m.predict_proba(X_test)[:, 1]
    return [name, accuracy_score(y_test, p), f1_score(y_test, p), roc_auc_score(y_test, pr)]
tbl = pd.DataFrame([report('RF default', RandomForestClassifier(random_state=RS).fit(X_train, y_train)),
                    report('RF Grid Search', grid_search.best_estimator_),
                    report('RF Random Search', rand_search.best_estimator_)],
                   columns=['Загвар', 'Accuracy', 'F1', 'ROC-AUC'])
print(tbl.round(4).to_string())

y_pred = grid_search.best_estimator_.predict(X_test)
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

xgb_model = XGBClassifier(eval_metric='logloss', random_state=RS)
xgb_model.fit(X_train, y_train)
y_pred_xgb = xgb_model.predict(X_test)
print("XGBoost (default):"); print(classification_report(y_test, y_pred_xgb))

xgb_gs = GridSearchCV(XGBClassifier(eval_metric='logloss', random_state=RS),
                      {'n_estimators': [100, 200, 300], 'max_depth': [2, 3, 4, 6], 'learning_rate': [0.03, 0.1, 0.3],
                       'subsample': [0.8, 1.0]}, cv=5, scoring='accuracy', n_jobs=-1).fit(X_train, y_train)
print("XGBoost best:", xgb_gs.best_params_)

all_models = {
    'Logistic Regression': make_pipeline(StandardScaler(), lr_clf()).fit(X_train, y_train),
    'Decision Tree (tuned)': gs_tree.best_estimator_.fit(X_train, y_train),
    'Random Forest (tuned)': grid_search.best_estimator_,
    'XGBoost (default)': xgb_model,
    'XGBoost (tuned)': xgb_gs.best_estimator_,
}
rows = []
for n, m in all_models.items():
    rows.append([n, m.score(X_train, y_train)] + report(n, m)[1:])
cmp = pd.DataFrame(rows, columns=['Загвар', 'Train acc', 'Test acc', 'F1', 'ROC-AUC'])
cmp['Train−Test зөрүү'] = cmp['Train acc'] - cmp['Test acc']
print(cmp.round(4).to_string())

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, n in zip(axes, ['Random Forest (tuned)', 'XGBoost (default)', 'XGBoost (tuned)']):
    ConfusionMatrixDisplay(confusion_matrix(y_test, all_models[n].predict(X_test)),
                           display_labels=['Нас барсан', 'Амьд']).plot(ax=ax, cmap='Blues', colorbar=False)
    ax.set_title(n)
plt.tight_layout(); plt.show()
ax = plt.gca()
for n, m in all_models.items():
    RocCurveDisplay.from_estimator(m, X_test, y_test, ax=ax, name=n)
plt.title('ROC муруй'); plt.show()

fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
cases = [('Underfit: мод depth=1', DecisionTreeClassifier(max_depth=1)),
         ('Overfit: мод depth=None', DecisionTreeClassifier(max_depth=None, random_state=RS)),
         ('Тохиромжтой: tuned RF', grid_search.best_estimator_)]
for ax, (n, m) in zip(axes, cases):
    sz, trs, vas = learning_curve(m, Xf[reduced], yf, cv=cvk, train_sizes=np.linspace(.1, 1, 8), n_jobs=-1)
    ax.plot(sz, trs.mean(1), 'o-', label='train'); ax.plot(sz, vas.mean(1), 's-', label='validation')
    ax.set_title(n); ax.set_xlabel('сургалтын жишээний тоо'); ax.legend()
axes[0].set_ylabel('accuracy'); plt.tight_layout(); plt.show()
