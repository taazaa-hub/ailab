import os, ssl, zipfile, urllib.request
import certifi
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs, make_moons, load_iris
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import jaccard_score, silhouette_score, adjusted_rand_score
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from scipy.cluster.hierarchy import linkage, dendrogram
RS = 42
plt.rcParams['figure.figsize'] = (7, 4.5)

url = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
if not os.path.exists("ml-latest-small/ratings.csv"):
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(url, context=context, timeout=60) as response, open("ml-latest-small.zip", "wb") as file:
        file.write(response.read())
    with zipfile.ZipFile("ml-latest-small.zip") as archive:
        archive.extractall(".")
movies = pd.read_csv("ml-latest-small/movies.csv")
ratings = pd.read_csv("ml-latest-small/ratings.csv")
print("Үнэлгээ:", ratings.shape, " Хэрэглэгч:", ratings.userId.nunique(), " Кино:", ratings.movieId.nunique())

user_movie_matrix = ratings.pivot(index='userId', columns='movieId', values='rating').fillna(0)
print(user_movie_matrix.shape)
print(user_movie_matrix.iloc[:5, :8])
print(f"Матрицын дүүргэлт (sparsity): {(user_movie_matrix > 0).values.mean():.2%} нүд л утгатай")

user1 = user_movie_matrix.iloc[0]
user2 = user_movie_matrix.iloc[1]
similarity = jaccard_score(user1 > 0, user2 > 0)
print(f"Jaccard Similarity (user 1, user 2): {similarity:.4f}")
print(f"  user1 үзсэн: {(user1 > 0).sum()}, user2 үзсэн: {(user2 > 0).sum()}, хоёулаа үзсэн: {((user1 > 0) & (user2 > 0)).sum()}")
print(f"Cosine Similarity (user 1, user 2):  {cosine_similarity([user1], [user2])[0, 0]:.4f}")
print(f"Euclidean distance (user 1, user 2): {euclidean_distances([user1], [user2])[0, 0]:.2f}")

B = (user_movie_matrix.values > 0)
inter = B[0] @ B.T.astype(int)
union = B[0].sum() + B.sum(1) - inter
jac = inter / union
cos = cosine_similarity(user_movie_matrix.values[:1], user_movie_matrix.values)[0]
euc = euclidean_distances(user_movie_matrix.values[:1], user_movie_matrix.values)[0]
sim = pd.DataFrame({'Jaccard': jac, 'Cosine': cos, 'Euclidean': euc, 'Үзсэн киноны тоо': B.sum(1)},
                   index=user_movie_matrix.index).drop(index=user_movie_matrix.index[0])
for col, asc in [('Jaccard', False), ('Cosine', False), ('Euclidean', True)]:
    print(f"\n{col}-ээр хамгийн төстэй 5 хэрэглэгч:")
    print(sim.sort_values(col, ascending=asc).head(5).round(3))
print("\nJaccard ба Cosine-ийн Spearman корреляц:", round(sim['Jaccard'].corr(sim['Cosine'], method='spearman'), 3))

top_neighbors = sim.sort_values('Jaccard', ascending=False).head(10).index
seen = set(user_movie_matrix.columns[B[0]])
cand = ratings[ratings.userId.isin(top_neighbors) & ~ratings.movieId.isin(seen)]
rec = cand.groupby('movieId').agg(хөршийн_тоо=('rating', 'size'), дундаж_оноо=('rating', 'mean'))
rec = rec[rec['хөршийн_тоо'] >= 3].sort_values(['хөршийн_тоо', 'дундаж_оноо'], ascending=False).head(10)
print("\nСанал болгох кинонууд:")
print(rec.join(movies.set_index('movieId')[['title']]).round(2).to_string())

X, y = make_blobs(n_samples=500, centers=3, random_state=RS, cluster_std=1.0)
kmeans = KMeans(n_clusters=3, n_init=10, random_state=RS)
kmeans.fit(X)
labels = kmeans.labels_
centroids = kmeans.cluster_centers_
plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', s=25)
plt.scatter(centroids[:, 0], centroids[:, 1], c='red', marker='X', s=250, edgecolor='k')
plt.title("K-Means Clustering (k=3)"); plt.show()
print("Кластерын төвүүд:\n", centroids.round(2))
print("Inertia:", round(kmeans.inertia_, 1), " Silhouette:", round(silhouette_score(X, labels), 3), " ARI:", round(adjusted_rand_score(y, labels), 3))

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
rows = []
for ax, k in zip(axes, [2, 3, 4]):
    km = KMeans(n_clusters=k, n_init=10, random_state=RS).fit(X)
    ax.scatter(X[:, 0], X[:, 1], c=km.labels_, cmap='viridis', s=15)
    ax.scatter(*km.cluster_centers_.T, c='red', marker='X', s=200, edgecolor='k')
    for i, c in enumerate(km.cluster_centers_):
        ax.annotate(f"({c[0]:.1f}, {c[1]:.1f})", c, textcoords='offset points', xytext=(8, 8), fontsize=8)
    ax.set_title(f"k={k}")
    rows.append([k, km.inertia_, silhouette_score(X, km.labels_), np.bincount(km.labels_).tolist()])
plt.tight_layout(); plt.show()
print("\nk-ийн харьцуулалт:")
print(pd.DataFrame(rows, columns=['k', 'Inertia', 'Silhouette', 'Кластер бүрийн цэгийн тоо']).round(3).to_string())

ks = range(1, 10)
inertias = [KMeans(k, n_init=10, random_state=RS).fit(X).inertia_ for k in ks]
plt.plot(ks, inertias, 'o-'); plt.xlabel('k'); plt.ylabel('Inertia (WCSS)'); plt.title('Elbow арга'); plt.show()

iris = load_iris()
Xi = StandardScaler().fit_transform(iris.data)
pca = PCA(n_components=2)
Xp = pca.fit_transform(Xi)
for i, n in enumerate(iris.target_names):
    plt.scatter(Xp[iris.target == i, 0], Xp[iris.target == i, 1], label=n, alpha=.75)
plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})"); plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
plt.legend(); plt.title('Iris — PCA 2D'); plt.show()
print("Тайлбарласан вариацын харьцаа:", pca.explained_variance_ratio_.round(4), " нийт:", pca.explained_variance_ratio_.sum().round(4))

load = pd.DataFrame(pca.components_.T, index=iris.feature_names, columns=['PC1', 'PC2'])
print(load.round(3))
plt.figure(figsize=(6, 6))
plt.scatter(Xp[:, 0], Xp[:, 1], c=iris.target, cmap='viridis', alpha=.3)
for f, (a, b) in load.iterrows():
    plt.arrow(0, 0, a * 3, b * 3, color='r', head_width=.08); plt.text(a * 3.3, b * 3.3, f, color='r', fontsize=9)
plt.title('PCA biplot'); plt.axis('equal'); plt.show()

km_full = KMeans(3, n_init=10, random_state=RS).fit(Xi)
km_pca = KMeans(3, n_init=10, random_state=RS).fit(Xp)
print("K-Means 4D өгөгдөл дээр: ARI =", round(adjusted_rand_score(iris.target, km_full.labels_), 3))
print("K-Means PCA 2D дээр:     ARI =", round(adjusted_rand_score(iris.target, km_pca.labels_), 3))
plt.scatter(Xp[:, 0], Xp[:, 1], c=km_pca.labels_, cmap='viridis', alpha=.7)
plt.scatter(*km_pca.cluster_centers_.T, c='red', marker='X', s=200)
plt.title('PCA 2D орон зай дахь K-Means кластерууд'); plt.xlabel('PC1'); plt.ylabel('PC2'); plt.show()

Xm, ym = make_moons(n_samples=500, noise=0.07, random_state=RS)
db = DBSCAN(eps=0.15, min_samples=5).fit(Xm)
lab = db.labels_
plt.scatter(Xm[:, 0], Xm[:, 1], c=lab, cmap='coolwarm', s=15)
plt.scatter(Xm[lab == -1, 0], Xm[lab == -1, 1], c='k', marker='x', s=30, label='шуугиан')
plt.title(f"DBSCAN (eps=0.15, min_samples=5): {len(set(lab)) - (-1 in lab)} кластер"); plt.legend(); plt.show()
print("ARI:", round(adjusted_rand_score(ym, lab), 3), " шуугиан цэг:", (lab == -1).sum())

fig, axes = plt.subplots(1, 4, figsize=(18, 4))
settings = [('DBSCAN eps=0.1', DBSCAN(eps=0.1, min_samples=5)), ('DBSCAN eps=0.2', DBSCAN(eps=0.2, min_samples=5)),
            ('DBSCAN eps=0.8', DBSCAN(eps=0.8, min_samples=5)), ('K-Means k=2', KMeans(2, n_init=10, random_state=RS))]
for ax, (n, a) in zip(axes, settings):
    l = a.fit_predict(Xm)
    ax.scatter(Xm[:, 0], Xm[:, 1], c=l, cmap='tab10', s=10)
    ax.set_title(f"{n}\nкластер={len(set(l)) - (-1 in l)}, шуугиан={(l == -1).sum()}, ARI={adjusted_rand_score(ym, l):.2f}", fontsize=9)
plt.tight_layout(); plt.show()

rows = []
for eps in [0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.8]:
    for ms in [3, 5, 10]:
        l = DBSCAN(eps=eps, min_samples=ms).fit_predict(Xm)
        rows.append([eps, ms, len(set(l)) - (-1 in l), (l == -1).sum(), adjusted_rand_score(ym, l)])
print("\nDBSCAN: eps ба min_samples-ээс хамаарсан кластерын тоо:")
print(pd.DataFrame(rows, columns=['eps', 'min_samples', 'кластерын тоо', 'шуугиан', 'ARI']).pivot(index='eps', columns='min_samples', values='кластерын тоо').to_string())

rng = np.random.default_rng(RS)
segments = {'Үнэнч, их зарцуулдаг': (40, 90000, 60, 3), 'Байнгын, бага зарцуулдаг': (35, 20000, 45, 5),
            'Ховор, их зарцуулдаг': (6, 80000, 12, 40), 'Идэвхгүй болсон': (4, 15000, 6, 120)}
cust = pd.DataFrame(np.vstack([rng.normal(mu, [6, 12000, 9, 10], size=(150, 4)) for mu in segments.values()]),
                    columns=['Total_Visits', 'Avg_Spend', 'Products_Viewed', 'Days_Since_Last_Visit']).clip(lower=0).round(0)
true_seg = np.repeat(np.arange(4), 150)
Xc = StandardScaler().fit_transform(cust)
Z = linkage(Xc, method='ward')
plt.figure(figsize=(12, 4)); dendrogram(Z, truncate_mode='lastp', p=30, leaf_rotation=90)
plt.title('Дендрограм (Ward)'); plt.ylabel('зай'); plt.show()
for link in ['ward', 'complete', 'average', 'single']:
    ag = AgglomerativeClustering(n_clusters=4, linkage=link).fit(Xc)
    print(f"{link:9s} silhouette={silhouette_score(Xc, ag.labels_):.3f}  ARI={adjusted_rand_score(true_seg, ag.labels_):.3f}")
cust['Cluster'] = AgglomerativeClustering(n_clusters=4, linkage='ward').fit_predict(Xc)
print("\nКластер бүрийн дундаж:")
print(cust.groupby('Cluster').mean().round(1).to_string())
