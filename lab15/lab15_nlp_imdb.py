import re, time, collections
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer, ENGLISH_STOP_WORDS
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay, classification_report
import torch, torch.nn as nn, torch.nn.functional as F
np.random.seed(42); torch.manual_seed(42)
torch.set_num_threads(4)

df = pd.read_csv('https://raw.githubusercontent.com/Ankit152/IMDB-sentiment-analysis/master/IMDB-Dataset.csv')
print(df.shape); print(df['sentiment'].value_counts())
df.head(3)

def clean(t):
    t = re.sub(r'<br\s*/?>', ' ', t)
    t = re.sub(r'<[^>]+>', ' ', t)
    t = t.lower()
    t = re.sub(r"[^a-z0-9'!?]+", ' ', t)
    return re.sub(r'\s+', ' ', t).strip()

df = df.drop_duplicates('review').reset_index(drop=True)
df['text'] = df['review'].map(clean)
df['label'] = (df['sentiment'] == 'positive').astype(int)
df['n_words'] = df['text'].str.split().str.len()
print("Давхардал хассаны дараа:", len(df))
print(df['n_words'].describe().round(1))
print("\nЖишээ (цэвэрлэсэн):", df['text'][0][:300])
df.groupby('sentiment')['n_words'].plot.hist(bins=60, alpha=.6, range=(0, 1000), legend=True)
plt.xlabel('үгийн тоо'); plt.title('Сэтгэгдлийн уртын тархалт'); plt.show()

def top_words(texts, n=15):
    c = collections.Counter(w for t in texts for w in t.split() if w not in ENGLISH_STOP_WORDS and len(w) > 2)
    return c.most_common(n)
print("Эерэг сэтгэгдлийн түгээмэл үгс:", top_words(df[df.label == 1].text.sample(5000, random_state=0)))
print("\nСөрөг сэтгэгдлийн түгээмэл үгс:", top_words(df[df.label == 0].text.sample(5000, random_state=0)))

X_train, X_test, y_train, y_test = train_test_split(df['text'], df['label'], test_size=0.2, random_state=42, stratify=df['label'])
print("Train:", len(X_train), " Test:", len(X_test))

t0 = time.time()
tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9, sublinear_tf=True, max_features=200000)
Xtr_tf = tfidf.fit_transform(X_train); Xte_tf = tfidf.transform(X_test)
print("TF-IDF матриц:", Xtr_tf.shape, f"({time.time() - t0:.0f} с)")

def metrics(name, y_true, y_pred, t):
    return [name, accuracy_score(y_true, y_pred), precision_score(y_true, y_pred), recall_score(y_true, y_pred), f1_score(y_true, y_pred), t]

results, models = [], {}
for name, m in [('Naive Bayes (BoW count)', None), ('Naive Bayes (TF-IDF)', MultinomialNB(alpha=0.1)),
                ('Logistic Regression (TF-IDF)', LogisticRegression(C=4, max_iter=2000)),
                ('Linear SVM (TF-IDF)', LinearSVC(C=0.5))]:
    t0 = time.time()
    if m is None:
        cv = CountVectorizer(min_df=3); Xa, Xb = cv.fit_transform(X_train), cv.transform(X_test)
        m = MultinomialNB().fit(Xa, y_train); pred = m.predict(Xb)
    else:
        m.fit(Xtr_tf, y_train); pred = m.predict(Xte_tf)
    models[name] = m
    results.append(metrics(name, y_test, pred, time.time() - t0))
pd.DataFrame(results, columns=['Загвар', 'Accuracy', 'Precision', 'Recall', 'F1', 'Хугацаа (с)']).round(4)

lr = models['Logistic Regression (TF-IDF)']
pred_lr = lr.predict(Xte_tf)
print(classification_report(y_test, pred_lr, target_names=['negative', 'positive'], digits=4))
ConfusionMatrixDisplay(confusion_matrix(y_test, pred_lr), display_labels=['negative', 'positive']).plot(cmap='Blues')
plt.title('Logistic Regression (TF-IDF)'); plt.show()

feat = np.array(tfidf.get_feature_names_out()); coef = lr.coef_[0]
order = np.argsort(coef)
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
ax[0].barh(feat[order[:20]], coef[order[:20]], color='firebrick'); ax[0].set_title('Хамгийн сөрөг жинтэй n-gram')
ax[1].barh(feat[order[-20:]], coef[order[-20:]], color='seagreen'); ax[1].set_title('Хамгийн эерэг жинтэй n-gram')
plt.tight_layout(); plt.show()

def tokens(t):
    w = t.split()
    return w + [a + '_' + b for a, b in zip(w, w[1:])]

cnt = collections.Counter(tok for t in X_train for tok in tokens(t))
vocab = {w: i + 1 for i, (w, c) in enumerate(cnt.most_common()) if c >= 3}
print("Толь бичгийн хэмжээ (unigram+bigram, ≥3 удаа):", len(vocab))

def encode(texts):
    ids, offsets = [], [0]
    for t in texts:
        x = [vocab[w] for w in tokens(t) if w in vocab] or [0]
        ids.extend(x); offsets.append(offsets[-1] + len(x))
    return torch.tensor(ids), torch.tensor(offsets[:-1])

class FastText(nn.Module):
    def __init__(self, n_vocab, dim=64):
        super().__init__()
        self.emb = nn.EmbeddingBag(n_vocab + 1, dim, mode='mean')
        self.fc = nn.Linear(dim, 2)
    def forward(self, ids, offsets):
        return self.fc(self.emb(ids, offsets))

Xtr_list, ytr_t = list(X_train), torch.tensor(y_train.values)
Xte_list, yte_t = list(X_test), torch.tensor(y_test.values)
ft = FastText(len(vocab))
opt = torch.optim.Adam(ft.parameters(), lr=5e-3)
t0 = time.time(); hist = []
for ep in range(5):
    ft.train(); perm = np.random.permutation(len(Xtr_list)); tl = 0
    for i in range(0, len(perm), 64):
        idx = perm[i:i + 64]
        ids, off = encode([Xtr_list[j] for j in idx])
        loss = F.cross_entropy(ft(ids, off), ytr_t[idx])
        opt.zero_grad(); loss.backward(); opt.step(); tl += loss.item() * len(idx)
    ft.eval()
    with torch.no_grad():
        pr = torch.cat([ft(*encode(Xte_list[i:i + 2000])).argmax(1) for i in range(0, len(Xte_list), 2000)])
    acc = (pr == yte_t).float().mean().item(); hist.append((tl / len(perm), acc))
    print(f"Эпох {ep + 1}: train loss={tl / len(perm):.4f}  test acc={acc:.4f}  ({time.time() - t0:.0f} с)")
results.append(metrics('fastText embedding (PyTorch)', y_test, pr.numpy(), time.time() - t0))

emb = ft.emb.weight.detach()
embn = F.normalize(emb, dim=1)
for w in ['excellent', 'terrible', 'boring', 'masterpiece']:
    sims = embn @ embn[vocab[w]]
    inv = {i: k for k, i in vocab.items()}
    best = [inv[i] for i in sims.argsort(descending=True)[1:8].tolist() if i in inv]
    print(f"'{w}'-тэй хамгийн ойр embedding: {best}")

from transformers import pipeline
clf = pipeline('sentiment-analysis', model='distilbert-base-uncased-finetuned-sst-2-english', truncation=True)
sample = X_test.sample(500, random_state=0)
t0 = time.time()
out = clf(list(sample), batch_size=16)
pred_tr = np.array([1 if o['label'] == 'POSITIVE' else 0 for o in out])
y_s = y_test.loc[sample.index].values
print(f"DistilBERT (SST-2), 500 сэтгэгдэл: accuracy={accuracy_score(y_s, pred_tr):.4f}  F1={f1_score(y_s, pred_tr):.4f}  ({time.time() - t0:.0f} с)")
print(f"Ижил 500 дээр Logistic Regression: accuracy={accuracy_score(y_s, lr.predict(tfidf.transform(sample))):.4f}")

res = pd.DataFrame(results, columns=['Загвар', 'Accuracy', 'Precision', 'Recall', 'F1', 'Хугацаа (с)'])
print(res.round(4).to_string(index=False))
res.set_index('Загвар')[['Accuracy', 'F1']].plot.barh(xlim=(0.8, 0.93), figsize=(8, 4)); plt.title('Загваруудын харьцуулалт'); plt.show()

proba = lr.predict_proba(Xte_tf)[:, 1]
err = pd.DataFrame({'text': X_test.values, 'y': y_test.values, 'p': proba})
err['wrong'] = (err.p > 0.5).astype(int) != err.y
worst = err[err.wrong].assign(conf=lambda d: (d.p - 0.5).abs()).sort_values('conf', ascending=False).head(4)
for _, r in worst.iterrows():
    print(f"Бодит={'pos' if r.y else 'neg'}  P(pos)={r.p:.2f}\n  {r.text[:350]}...\n")
err['len'] = err.text.str.split().str.len()
err['len_bin'] = pd.qcut(err['len'], 5)
print("Сэтгэгдлийн уртаар алдааны хувь:\n", err.groupby('len_bin', observed=True)['wrong'].mean().round(4))

custom = ["This movie was absolutely wonderful, the acting was brilliant!",
          "Worst film I have ever seen. A total waste of time.",
          "The plot was not bad, but the ending was disappointing.",
          "I didn't expect much, but it turned out to be surprisingly good.",
          "Not good at all."]
cc = [clean(t) for t in custom]
p_lr = lr.predict_proba(tfidf.transform(cc))[:, 1]
with torch.no_grad(): p_ft = F.softmax(ft(*encode(cc)), 1)[:, 1].numpy()
pd.DataFrame({'Сэтгэгдэл': custom, 'LogReg P(pos)': p_lr.round(3), 'fastText P(pos)': p_ft.round(3)})
