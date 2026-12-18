import os, time, urllib.request
import numpy as np
import matplotlib.pyplot as plt

if not os.path.exists('mnist.npz'):
    urllib.request.urlretrieve('https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz', 'mnist.npz')
with np.load('mnist.npz') as f:
    Xtr, Ytr, Xte, Yte = f['x_train'], f['y_train'], f['x_test'], f['y_test']
print(Xtr.shape, Ytr.shape, Xte.shape, Yte.shape)
fac = 5
np.random.seed(0)

class Linear_Layer:
    def __init__(self, in_dim, out_dim, alpha=0.01, Theta=None, bias=None):
        self.alpha = alpha
        if Theta is None:
            self.Theta = np.random.randn(in_dim, out_dim) / fac
        else:
            self.Theta = Theta
        if bias is None:
            self.bias = np.random.randn(out_dim) / fac
        else:
            self.bias = bias
    def forward_pass(self, X):
        self.X = X
        self.z = np.matmul(self.X, self.Theta) + self.bias
        return self.z
    def backprop(self, grad_previous):
        t = self.X.shape[0]
        self.grad = np.matmul(self.X.transpose(), grad_previous) / t
        self.grad_bias = np.sum(grad_previous, axis=0) / t
        self.grad_a = np.matmul(grad_previous, self.Theta.transpose())
        return self.grad_a
    def applying_sgd(self):
        self.Theta = self.Theta - (self.alpha * self.grad)
        self.bias = self.bias - (self.alpha * self.grad_bias)


class ConvLayer:
    def __init__(self, filter_dim=3, stride=1, pad=1, alpha=0.01):
        self.filter_dim = filter_dim
        self.stride = stride
        self.filter = np.random.randn(self.filter_dim, self.filter_dim)
        self.filter = self.filter / self.filter.sum()
        self.bias = np.random.rand() / 10
        self.pad = pad
        self.alpha = alpha
    def convolving(self, X, fil, dimen_x, dimen_y):
        z = np.zeros((dimen_x, dimen_y))
        for i in range(dimen_x):
            for ii in range(dimen_y):
                temp = np.multiply(X[i * self.stride:i * self.stride + fil.shape[0], ii * self.stride:ii * self.stride + fil.shape[1]], fil)
                z[i, ii] = temp.sum()
        return z
    def forward_pass(self, X):
        self.X = X
        (d, p, t) = self.X.shape
        dimen_x = int(((p - self.filter_dim) / self.stride) + 1)
        dimen_y = int(((t - self.filter_dim) / self.stride) + 1)
        self.z = np.zeros((d, dimen_x, dimen_y))
        for i in range(d):
            self.z[i] = self.convolving(X[i], self.filter, dimen_x, dimen_y) + self.bias
        return self.z
    def backprop(self, grad_z):
        (d, p, t) = grad_z.shape
        filter_1 = np.flip((np.flip(self.filter, axis=0)), axis=1)
        self.grads = np.zeros((d, p, t))
        for i in range(d):
            self.grads[i] = self.convolving(np.pad(grad_z[i], ((1, 1), (1, 1)), 'constant', constant_values=0), filter_1, p, t)
        self.grads = np.pad(self.grads, ((0, 0), (1, 1), (1, 1)), 'constant', constant_values=0)
        self.grad_filter = np.zeros((self.filter_dim, self.filter_dim))
        for i in range(self.filter_dim):
            for ii in range(self.filter_dim):
                self.grad_filter[i, ii] = (np.multiply(grad_z, self.X[:, i:p + i, ii:t + ii])).sum()
        self.grad_filter = self.grad_filter / (d * grad_z.shape[1] * grad_z.shape[2])
        self.grad_bias = (grad_z.sum()) / (d * grad_z.shape[1] * grad_z.shape[2])
        return self.grads
    def applying_sgd(self):
        self.filter = self.filter - self.alpha * self.grad_filter
        self.bias = self.bias - self.alpha * self.grad_bias
    def change_alpha(self):
        self.alpha = self.alpha / 10


class Pooling:
    def __init__(self, pool_dim=2, stride=2):
        self.pool_dim = pool_dim
        self.stride = stride
    def forward_pass(self, data):
        (q, p, t) = data.shape
        z_x = int((p - self.pool_dim) / self.stride) + 1
        z_y = int((t - self.pool_dim) / self.stride) + 1
        after_pool = np.zeros((q, z_x, z_y))
        for ii in range(0, q):
            liss = []
            for i in range(0, p, self.stride):
                for j in range(0, t, self.stride):
                    if (i + self.pool_dim <= p) and (j + self.pool_dim <= t):
                        temp = data[ii, i:i + self.pool_dim, j:j + self.pool_dim]
                        temp_1 = np.max(temp)
                        liss.append(temp_1)
            liss = np.asarray(liss)
            liss = liss.reshape((z_x, z_y))
            after_pool[ii] = liss
            del liss
        return after_pool
    def backprop(self, pooled):
        (a, b, c) = pooled.shape
        cheated = np.zeros((a, 2 * b, 2 * c))
        for k in range(0, a):
            pooled_transpose_re = pooled[k].reshape((b * c))
            count = 0
            for i in range(0, 2 * b, self.stride):
                for j in range(0, 2 * c, self.stride):
                    cheated[k, i:i + self.stride, j:j + self.stride] = pooled_transpose_re[count]
                    count = count + 1
        return cheated
    def applying_sgd(self):
        pass


class softmax:
    def __init__(self):
        pass
    def expansion(self, t):
        (a,) = t.shape
        Y = np.zeros((a, 10))
        for i in range(0, a):
            Y[i, t[i]] = 1
        return Y
    def forward_pass(self, z):
        self.z = z
        (p, t) = self.z.shape
        self.a = np.zeros((p, t))
        for i in range(0, p):
            e = np.exp(self.z[i] - np.max(self.z[i]))
            for ii in range(0, t):
                self.a[i, ii] = e[ii] / e.sum()
        return self.a
    def backprop(self, Y):
        y = self.expansion(Y)
        self.grad = (self.a - y)
        return self.grad
    def applying_sgd(self):
        pass


class relu:
    def __init__(self):
        pass
    def forward_pass(self, z):
        if (len(z.shape) == 3):
            z_temp = z.reshape((z.shape[0], z.shape[1] * z.shape[2]))
            z_temp_1 = self.forward_pass(z_temp)
            self.a_1 = z_temp_1.reshape((z.shape[0], z.shape[1], z.shape[2]))
            return (self.a_1)
        else:
            (p, t) = z.shape
            self.a = np.zeros((p, t))
            for i in range(0, p):
                for ii in range(0, t):
                    self.a[i, ii] = max([0, z[i, ii]])
            return self.a
    def derivative(self, a):
        if a > 0:
            return 1
        else:
            return 0
    def backprop(self, grad_previous):
        if (len(grad_previous.shape) == 3):
            (d, p, t) = grad_previous.shape
            self.grad = np.zeros((d, p, t))
            for i in range(d):
                for ii in range(p):
                    for iii in range(t):
                        self.grad[i, ii, iii] = (grad_previous[i, ii, iii] * self.derivative(self.a_1[i, ii, iii]))
            return (self.grad)
        else:
            (p, t) = grad_previous.shape
            self.grad = np.zeros((p, t))
            for i in range(p):
                for ii in range(t):
                    self.grad[i, ii] = grad_previous[i, ii] * self.derivative(self.a[i, ii])
            return (self.grad)
    def applying_sgd(self):
        pass


class padding():
    def __init__(self, pad=1):
        self.pad = pad
    def forward_pass(self, data):
        X = np.pad(data, ((0, 0), (self.pad, self.pad), (self.pad, self.pad)), 'constant', constant_values=0)
        return X
    def backprop(self, y):
        return (y[:, 1:(y.shape[1] - 1), 1:(y.shape[2] - 1)])
    def applying_sgd(self):
        pass


class reshaping:
    def __init__(self):
        pass
    def forward_pass(self, a):
        self.shape_a = a.shape
        self.final_a = a.reshape(self.shape_a[0], self.shape_a[1] * self.shape_a[2])
        return self.final_a
    def backprop(self, q):
        return (q.reshape(self.shape_a[0], self.shape_a[1], self.shape_a[2]))
    def applying_sgd(self):
        pass


class cross_entropy:
    def __init__(self):
        pass
    def expansion(self, t):
        (a,) = t.shape
        Y = np.zeros((a, 10))
        for i in range(0, a):
            Y[i, t[i]] = 1
        return Y
    def loss(self, A, Y):
        exp_Y = self.expansion(Y)
        (u, i) = A.shape
        loss_matrix = np.zeros((u, i))
        for j in range(u):
            for jj in range(i):
                if exp_Y[j, jj] == 0:
                    loss_matrix[j, jj] = np.log(1 - A[j, jj])
                else:
                    loss_matrix[j, jj] = np.log(A[j, jj])
        return ((-(loss_matrix.sum())) / u)


class accuracy:
    def __init__(self):
        pass
    def value(self, out, Y):
        self.out = np.argmax(out, axis=1)
        p = self.out.shape[0]
        total = 0
        for i in range(p):
            if Y[i] == self.out[i]:
                total += 1
        return total / p


class ConvNet:
    def __init__(self, Network):
        self.Network = Network
    def forward_pass(self, X):
        n = X
        for i in self.Network:
            n = i.forward_pass(n)
        return n
    def backprop(self, Y):
        m = Y
        for i in (reversed(self.Network)):
            m = i.backprop(m)
    def applying_sgd(self):
        for i in self.Network:
            i.applying_sgd()

X_training = Xtr[:1000, :, :]
Y_training = Ytr[:1000]
X_training = X_training / 255
al = 0.3
stopper = 85.0

complete_NN = ConvNet([
    padding(), ConvLayer(), Pooling(), relu(),
    padding(), ConvLayer(), Pooling(), relu(),
    ConvLayer(), relu(),
    reshaping(),
    Linear_Layer(5 * 5, 24, alpha=al), relu(),
    Linear_Layer(24, 10, alpha=al),
    softmax()])

CE = cross_entropy()
acc = accuracy()
epochs = 3
broke = 0
batches = 100
t0 = time.time()
for i in range(epochs):
    k = 0
    for j in range(batches, 1001, batches):
        out = complete_NN.forward_pass(X_training[k:j])
        print("epoch:{} \t batch: {} \t loss: \t {}".format(i + 1, int(j / batches), CE.loss(out, Y_training[k:j])), end="\t")
        accur = acc.value(out, Y_training[k:j]) * 100
        print("accuracy: {}".format(accur))
        if accur >= stopper:
            broke = 1
            break
        complete_NN.backprop(Y_training[k:j])
        complete_NN.applying_sgd()
        k = j
    if broke == 1:
        break

out = complete_NN.forward_pass(X_training)
print("The final loss is {}".format(CE.loss(out, Y_training)))
print("The final accuracy on train set is {}".format(acc.value(out, Y_training) * 100))
Xtest = Xte[:1000] / 255
out_1 = complete_NN.forward_pass(Xtest)
print("The accuracy on test set (1000) is {}".format(acc.value(out_1, Yte[:1000]) * 100))
print(f"Хугацаа: {time.time() - t0:.1f} с")

def im2col(X, F, stride=1):
    N, C, H, W = X.shape
    Ho, Wo = (H - F) // stride + 1, (W - F) // stride + 1
    s = X.strides
    cols = np.lib.stride_tricks.as_strided(X, shape=(N, C, F, F, Ho, Wo),
                                           strides=(s[0], s[1], s[2], s[3], s[2] * stride, s[3] * stride))
    return cols.transpose(0, 4, 5, 1, 2, 3).reshape(N * Ho * Wo, C * F * F), Ho, Wo

def col2im(cols, shape, F, Ho, Wo, stride=1):
    N, C, H, W = shape
    cols = cols.reshape(N, Ho, Wo, C, F, F)
    X = np.zeros((N, H, W, C), dtype=cols.dtype)
    for i in range(F):
        for j in range(F):
            X[:, i:i + stride * Ho:stride, j:j + stride * Wo:stride, :] += cols[:, :, :, :, i, j]
    return X.transpose(0, 3, 1, 2)


class Layer:
    params = ()
    def step(self, lr, mom=0.9):
        for name in self.params:
            v = getattr(self, 'v_' + name, 0)
            v = mom * v - lr * getattr(self, 'd' + name)
            setattr(self, 'v_' + name, v)
            setattr(self, name, getattr(self, name) + v)


class ConvLayerMulti(Layer):
    params = ('W', 'b')
    def __init__(self, in_ch, out_ch, F=3, pad=1, stride=1):
        self.F, self.pad, self.stride = F, pad, stride
        self.W = (np.random.randn(out_ch, in_ch * F * F) * np.sqrt(2.0 / (in_ch * F * F))).astype(np.float32)
        self.b = np.zeros(out_ch, dtype=np.float32)
    def forward(self, X):
        if self.pad:
            X = np.pad(X, ((0, 0), (0, 0), (self.pad,) * 2, (self.pad,) * 2))
        self.Xshape = X.shape
        self.cols, self.Ho, self.Wo = im2col(X, self.F, self.stride)
        Z = self.cols @ self.W.T + self.b
        return Z.reshape(X.shape[0], self.Ho, self.Wo, -1).transpose(0, 3, 1, 2)
    def backward(self, g):
        N, K = g.shape[0], g.shape[1]
        g2 = g.transpose(0, 2, 3, 1).reshape(-1, K)
        self.dW = g2.T @ self.cols / N
        self.db = g2.sum(0) / N
        dX = col2im(g2 @ self.W, self.Xshape, self.F, self.Ho, self.Wo, self.stride)
        if self.pad:
            dX = dX[:, :, self.pad:-self.pad, self.pad:-self.pad]
        return dX


class MaxPool(Layer):
    def forward(self, X):
        N, C, H, W = X.shape
        Xr = X[:, :, :H // 2 * 2, :W // 2 * 2].reshape(N, C, H // 2, 2, W // 2, 2)
        out = Xr.max(axis=(3, 5))
        self.mask = (Xr == out[:, :, :, None, :, None])
        self.shape = X.shape
        return out
    def backward(self, g):
        N, C, H, W = self.shape
        d = (self.mask * g[:, :, :, None, :, None]).reshape(N, C, H // 2 * 2, W // 2 * 2)
        out = np.zeros(self.shape, dtype=g.dtype); out[:, :, :H // 2 * 2, :W // 2 * 2] = d
        return out


class ReLU(Layer):
    def forward(self, X):
        self.m = X > 0
        return X * self.m
    def backward(self, g):
        return g * self.m


class Flatten(Layer):
    def forward(self, X):
        self.shape = X.shape
        return X.reshape(X.shape[0], -1)
    def backward(self, g):
        return g.reshape(self.shape)


class Dense(Layer):
    params = ('W', 'b')
    def __init__(self, n_in, n_out):
        self.W = (np.random.randn(n_in, n_out) * np.sqrt(2.0 / n_in)).astype(np.float32)
        self.b = np.zeros(n_out, dtype=np.float32)
    def forward(self, X):
        self.X = X
        return X @ self.W + self.b
    def backward(self, g):
        N = g.shape[0]
        self.dW = self.X.T @ g / N
        self.db = g.sum(0) / N
        return g @ self.W.T


class SoftmaxCE(Layer):
    def forward(self, Z):
        e = np.exp(Z - Z.max(1, keepdims=True))
        self.P = e / e.sum(1, keepdims=True)
        return self.P
    def loss(self, y):
        return -np.log(self.P[np.arange(len(y)), y] + 1e-12).mean()
    def backward(self, y):
        g = self.P.copy(); g[np.arange(len(y)), y] -= 1
        return g


class Net:
    def __init__(self, layers):
        self.layers = layers
    def forward(self, X):
        for l in self.layers:
            X = l.forward(X)
        return X
    def backward(self, y):
        g = y
        for l in reversed(self.layers):
            g = l.backward(g)
    def step(self, lr):
        for l in self.layers:
            l.step(lr)
    def predict(self, X, bs=1000):
        return np.concatenate([self.forward(X[i:i + bs]).argmax(1) for i in range(0, len(X), bs)])

np.random.seed(1)
chk = Net([ConvLayerMulti(2, 3), ReLU(), MaxPool(), Flatten(), Dense(3 * 3 * 3, 4), SoftmaxCE()])
Xc = np.random.randn(5, 2, 6, 6); yc = np.random.randint(0, 4, 5)
for l in chk.layers:
    for p in l.params:
        setattr(l, p, getattr(l, p).astype(np.float64))
chk.forward(Xc); chk.backward(yc)
conv = chk.layers[0]
num = np.zeros_like(conv.W); h = 1e-5
for idx in np.ndindex(conv.W.shape):
    old = conv.W[idx]
    conv.W[idx] = old + h; chk.forward(Xc); lp = chk.layers[-1].loss(yc)
    conv.W[idx] = old - h; chk.forward(Xc); lm = chk.layers[-1].loss(yc)
    conv.W[idx] = old; num[idx] = (lp - lm) / (2 * h)
print("Gradient check — conv W, харьцангуй алдаа:", np.abs(num - conv.dW).max() / np.abs(num).max())

def count_params(net):
    rows, total = [], 0
    for l in net.layers:
        n = sum(getattr(l, p).size for p in l.params)
        total += n
        if n:
            rows.append((type(l).__name__, tuple(getattr(l, 'W').shape), n))
    return rows, total

def train(net, X, y, Xv, yv, epochs=3, bs=64, lr=0.05, decay=0.5, log_every=200, name=''):
    hist = {'loss': [], 'train_acc': [], 'test_acc': []}
    n = len(X); t0 = time.time()
    for ep in range(epochs):
        perm = np.random.permutation(n); run_l, run_a = [], []
        for it, i in enumerate(range(0, n, bs)):
            idx = perm[i:i + bs]
            P = net.forward(X[idx]); sm = net.layers[-1]
            run_l.append(sm.loss(y[idx])); run_a.append((P.argmax(1) == y[idx]).mean())
            net.backward(y[idx]); net.step(lr)
            if (it + 1) % log_every == 0:
                hist['loss'].append(np.mean(run_l[-log_every:]))
        te = (net.predict(Xv) == yv).mean()
        hist['train_acc'].append(np.mean(run_a)); hist['test_acc'].append(te)
        print(f"{name} эпох {ep + 1}: loss={np.mean(run_l):.4f}  train acc={np.mean(run_a):.4f}  test acc={te:.4f}  ({time.time() - t0:.0f} с)")
        lr *= decay
    return hist

X1000 = (Xtr[:1000] / 255.0)[:, None].astype(np.float64)
Xall = (Xtr / 255.0)[:, None].astype(np.float32)
Xtest_all = (Xte / 255.0)[:, None].astype(np.float32)

np.random.seed(0)
multi = Net([ConvLayerMulti(1, 8), MaxPool(), ReLU(),
             ConvLayerMulti(8, 16), MaxPool(), ReLU(),
             ConvLayerMulti(16, 16, pad=0), ReLU(),
             Flatten(), Dense(16 * 5 * 5, 24), ReLU(), Dense(24, 10), SoftmaxCE()])
h_multi1000 = train(multi, X1000, Ytr[:1000], Xtest_all[:1000], Yte[:1000], epochs=3, bs=100, lr=0.05, decay=1.0, name='Олон кернэл (1000 зураг)')

orig_params = [('ConvLayer 1', 3 * 3 + 1), ('ConvLayer 2', 3 * 3 + 1), ('ConvLayer 3', 3 * 3 + 1),
               ('Linear_Layer 25→24', 25 * 24 + 24), ('Linear_Layer 24→10', 24 * 10 + 10)]
print("Материалын (нэг кернэлтэй) загвар:")
for n, p in orig_params: print(f"  {n:22s} {p:6d}")
print(f"  {'НИЙТ':22s} {sum(p for _, p in orig_params):6d}")
ver = sum(l.filter.size + 1 for l in complete_NN.Network if isinstance(l, ConvLayer)) + \
      sum(l.Theta.size + l.bias.size for l in complete_NN.Network if isinstance(l, Linear_Layer))
print("  (объектоос шалгасан нийт:", ver, ")")

rows, total = count_params(multi)
print("\nОлон кернэлтэй загвар:")
for n, s, p in rows: print(f"  {n:16s} W{str(s):12s} {p:6d}")
print(f"  {'НИЙТ':29s} {total:6d}")

np.random.seed(0)
full = Net([ConvLayerMulti(1, 8), MaxPool(), ReLU(),
            ConvLayerMulti(8, 16), MaxPool(), ReLU(),
            ConvLayerMulti(16, 16, pad=0), ReLU(),
            Flatten(), Dense(16 * 5 * 5, 24), ReLU(), Dense(24, 10), SoftmaxCE()])
h_full = train(full, Xall, Ytr, Xtest_all, Yte, epochs=3, bs=64, lr=0.05, name='60k өгөгдөл')

np.random.seed(0)
deep = Net([ConvLayerMulti(1, 16), ReLU(), ConvLayerMulti(16, 16), ReLU(), MaxPool(),
            ConvLayerMulti(16, 32), ReLU(), ConvLayerMulti(32, 32), ReLU(), MaxPool(),
            Flatten(), Dense(32 * 7 * 7, 128), ReLU(), Dense(128, 10), SoftmaxCE()])
rows, total = count_params(deep)
for n, s, p in rows: print(f"  {n:16s} W{str(s):12s} {p:7d}")
print(f"  НИЙТ параметр: {total}")
h_deep = train(deep, Xall, Ytr, Xtest_all, Yte, epochs=2, bs=64, lr=0.03, name='Гүн загвар')

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].plot(h_full['loss'], label='Даалгавар 4 (3 conv)'); ax[0].plot(h_deep['loss'], label='Даалгавар 5 (гүн, 4 conv)')
ax[0].set_xlabel('×200 алхам'); ax[0].set_ylabel('loss'); ax[0].legend(); ax[0].set_title('Сургалтын алдагдал')
ax[1].plot(range(1, 4), h_full['test_acc'], 'o-', label='Даалгавар 4'); ax[1].plot(range(1, len(h_deep['test_acc']) + 1), h_deep['test_acc'], 's-', label='Даалгавар 5')
ax[1].set_xlabel('эпох'); ax[1].set_ylabel('test accuracy'); ax[1].legend(); ax[1].set_title('Test нарийвчлал'); plt.show()

pred = deep.predict(Xtest_all)
wrong = np.flatnonzero(pred != Yte)[:12]
fig, axes = plt.subplots(2, 6, figsize=(12, 4.5))
for a, i in zip(axes.flat, wrong):
    a.imshow(Xte[i], cmap='gray'); a.set_title(f"бодит {Yte[i]} / таамаг {pred[i]}", fontsize=8); a.axis('off')
plt.suptitle('Гүн загварын алдсан жишээнүүд'); plt.show()
cm = np.zeros((10, 10), int)
np.add.at(cm, (Yte, pred), 1)
print("Confusion matrix (мөр = бодит, багана = таамаг):\n", cm)

w1 = deep.layers[0].W.reshape(16, 3, 3)
fig, axes = plt.subplots(2, 8, figsize=(10, 3))
for a, k in zip(axes.flat, w1): a.imshow(k, cmap='gray'); a.axis('off')
plt.suptitle('Эхний conv давхаргын сурсан 16 кернэл'); plt.show()
