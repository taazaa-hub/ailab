import time, copy
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

torch.manual_seed(0); np.random.seed(0)
torch.set_num_threads(4)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("device:", device)

tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
train_data = datasets.MNIST('./data', train=True, transform=tf, download=True)
test_data = datasets.MNIST('./data', train=False, transform=tf, download=True)
train_dl = DataLoader(train_data, batch_size=128, shuffle=True)
test_dl = DataLoader(test_data, batch_size=1000, shuffle=False)
print(len(train_data), len(test_data))

class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.block1 = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
                                    nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2))
        self.block2 = nn.Sequential(nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                                    nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 7 * 7, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 10))
    def forward(self, x):
        f = self.block2(self.block1(x))
        return self.head(f), f


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                                      nn.Conv2d(4, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(8 * 7 * 7, 32), nn.ReLU(), nn.Linear(32, 10))
    def forward(self, x):
        f = self.features(x)
        return self.head(f), f


class StudentMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, 800); self.bn1 = nn.BatchNorm1d(800)
        self.fc2 = nn.Linear(800, 800); self.bn2 = nn.BatchNorm1d(800)
        self.fc3 = nn.Linear(800, 10)
    def forward(self, x):
        x = x.view(-1, 28 * 28)
        h = F.relu(self.bn2(self.fc2(F.relu(self.bn1(self.fc1(x))))))
        return self.fc3(h), h


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

for m in [Teacher(), Student(), StudentMLP()]:
    lo, fe = m(torch.randn(2, 1, 28, 28))
    print(f"{type(m).__name__:10s} параметр: {n_params(m):>9,d}   logits {tuple(lo.shape)}  завсрын шинж {tuple(fe.shape)}")

def distillation(y, labels, teacher_scores, T, alpha):
    return nn.KLDivLoss(reduction='batchmean')(F.log_softmax(y / T, dim=1), F.softmax(teacher_scores / T, dim=1)) * (T * T * alpha) \
        + F.cross_entropy(y, labels) * (1. - alpha)


@torch.no_grad()
def evaluate(model, dl=test_dl):
    model.eval(); correct, loss, n = 0, 0.0, 0
    for xb, yb in dl:
        xb, yb = xb.to(device), yb.to(device)
        out, _ = model(xb)
        loss += F.cross_entropy(out, yb, reduction='sum').item()
        correct += (out.argmax(1) == yb).sum().item(); n += len(yb)
    return loss / n, correct / n


def fit(model, dl, epochs, mode='ce', teacher=None, regressor=None, T=20.0, alpha=0.7, beta=1.0, lr=1e-3, name=''):
    params = list(model.parameters()) + (list(regressor.parameters()) if regressor is not None else [])
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, epochs // 2), gamma=0.3)
    hist = {'train_loss': [], 'hint_loss': [], 'val_loss': [], 'val_acc': []}
    if teacher is not None: teacher.eval()
    t0 = time.time()
    for ep in range(epochs):
        model.train(); tl, hl, n = 0.0, 0.0, 0
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            out, feat = model(xb)
            if mode == 'ce':
                loss = F.cross_entropy(out, yb)
            else:
                with torch.no_grad():
                    t_out, t_feat = teacher(xb)
                loss = distillation(out, yb, t_out, T, alpha)
                if mode == 'hint':
                    h = F.mse_loss(regressor(feat), t_feat)
                    loss = loss + beta * h; hl += h.item() * len(yb)
            opt.zero_grad(); loss.backward(); opt.step()
            tl += loss.item() * len(yb); n += len(yb)
        sched.step()
        vl, va = evaluate(model)
        hist['train_loss'].append(tl / n); hist['hint_loss'].append(hl / n); hist['val_loss'].append(vl); hist['val_acc'].append(va)
        extra = f"  hint MSE={hl / n:.4f}" if mode == 'hint' else ''
        print(f"[{name}] эпох {ep + 1}/{epochs}  train loss={tl / n:.4f}{extra}  val loss={vl:.4f}  val acc={va * 100:.2f}%  ({time.time() - t0:.0f} с)")
    return hist

teacher = Teacher().to(device)
h_teacher = fit(teacher, train_dl, epochs=4, mode='ce', name='Teacher')
torch.save(teacher.state_dict(), 'teacher_weights.pt')
print(f"Teacher accuracy: {h_teacher['val_acc'][-1] * 100:.2f}%")

EPOCHS = 4
torch.manual_seed(1); init_state = Student().state_dict()

def new_student():
    s = Student().to(device); s.load_state_dict(copy.deepcopy(init_state)); return s

def new_regressor():
    torch.manual_seed(2)
    return nn.Conv2d(8, 64, kernel_size=1).to(device)

results = {}
s_ce = new_student(); results['Student (scratch)'] = fit(s_ce, train_dl, EPOCHS, mode='ce', name='scratch')
s_kd = new_student(); results['Student + KD (лаб)'] = fit(s_kd, train_dl, EPOCHS, mode='kd', teacher=teacher, name='KD')
s_hint = new_student(); reg = new_regressor()
results['Student + Hint MSE + KD'] = fit(s_hint, train_dl, EPOCHS, mode='hint', teacher=teacher, regressor=reg, beta=1.0, name='Hint+KD')

torch.manual_seed(1)
mlp_ce = StudentMLP().to(device); results['MLP Student (scratch)'] = fit(mlp_ce, train_dl, EPOCHS, mode='ce', name='MLP scratch')
torch.manual_seed(1)
mlp_kd = StudentMLP().to(device); results['MLP Student + KD (лаб)'] = fit(mlp_kd, train_dl, EPOCHS, mode='kd', teacher=teacher, name='MLP KD')

small_idx = torch.randperm(len(train_data), generator=torch.Generator().manual_seed(0))[:5000]
small_dl = DataLoader(Subset(train_data, small_idx), batch_size=64, shuffle=True)
SMALL_EPOCHS = 10
small = {}
s1 = new_student(); small['Student (scratch)'] = fit(s1, small_dl, SMALL_EPOCHS, mode='ce', name='5k scratch')
s2 = new_student(); small['Student + KD (лаб)'] = fit(s2, small_dl, SMALL_EPOCHS, mode='kd', teacher=teacher, name='5k KD')
s3 = new_student(); r3 = new_regressor()
small['Student + Hint MSE + KD'] = fit(s3, small_dl, SMALL_EPOCHS, mode='hint', teacher=teacher, regressor=r3, beta=1.0, name='5k Hint+KD')

import pandas as pd
params = {'Teacher': n_params(teacher), 'Student (scratch)': n_params(s_ce), 'Student + KD (лаб)': n_params(s_kd),
          'Student + Hint MSE + KD': n_params(s_hint), 'MLP Student (scratch)': n_params(mlp_ce), 'MLP Student + KD (лаб)': n_params(mlp_kd)}
rows = [['Teacher', '60k', params['Teacher'], h_teacher['val_acc'][-1] * 100, h_teacher['val_loss'][-1]]]
for k, h in results.items():
    rows.append([k, '60k', params[k], h['val_acc'][-1] * 100, h['val_loss'][-1]])
for k, h in small.items():
    rows.append([k, '5k', params[k], h['val_acc'][-1] * 100, h['val_loss'][-1]])
tbl = pd.DataFrame(rows, columns=['Загвар', 'Сургалтын өгөгдөл', 'Параметр', 'Test accuracy (%)', 'Test loss'])
tbl['Teacher-ийн хэмжээний %'] = (tbl['Параметр'] / params['Teacher'] * 100).round(2)
tbl.round(3)

fig, ax = plt.subplots(1, 2, figsize=(14, 4))
for k in ['Student (scratch)', 'Student + KD (лаб)', 'Student + Hint MSE + KD']:
    ax[0].plot(range(1, EPOCHS + 1), np.array(results[k]['val_acc']) * 100, 'o-', label=k)
    ax[1].plot(range(1, SMALL_EPOCHS + 1), np.array(small[k]['val_acc']) * 100, 'o-', label=k)
ax[0].axhline(h_teacher['val_acc'][-1] * 100, ls='--', c='gray', label='Teacher')
ax[0].set_title('Test accuracy — 60,000 зураг'); ax[1].set_title('Test accuracy — 5,000 зураг')
for a in ax: a.set_xlabel('эпох'); a.set_ylabel('%'); a.legend(fontsize=8)
plt.tight_layout(); plt.show()

xb, yb = next(iter(test_dl)); xb = xb[:6].to(device)
teacher.eval(); s_hint.eval(); s_kd.eval()
with torch.no_grad():
    _, tf_ = teacher(xb); _, sf = s_hint(xb); _, sf_kd = s_kd(xb)
    sf_r = reg(sf)
    print("Завсрын MSE — Teacher vs Hint-student (регрессортой):", F.mse_loss(sf_r, tf_).item())
fig, axes = plt.subplots(4, 6, figsize=(12, 8))
for i in range(6):
    axes[0, i].imshow(xb[i, 0].cpu(), cmap='gray')
    axes[1, i].imshow(tf_[i].mean(0).cpu(), cmap='magma')
    axes[2, i].imshow(sf_r[i].mean(0).cpu(), cmap='magma')
    axes[3, i].imshow(sf_kd[i].mean(0).cpu(), cmap='magma')
for a, t in zip(axes[:, 0], ['Оролт', 'Teacher шинж', 'Hint student (r(f))', 'KD student шинж']):
    a.set_ylabel(t)
for a in axes.flat: a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.show()
