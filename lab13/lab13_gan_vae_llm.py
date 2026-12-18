import time, math
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import make_grid

torch.manual_seed(0); np.random.seed(0)
torch.set_num_threads(4)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

tf_gan = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
tf_01 = transforms.ToTensor()
train_gan = datasets.MNIST('./data', train=True, download=True, transform=tf_gan)
train_01 = datasets.MNIST('./data', train=True, download=True, transform=tf_01)
test_01 = datasets.MNIST('./data', train=False, download=True, transform=tf_01)
print(len(train_gan), len(test_01), device)

def show(imgs, title, nrow=10):
    g = make_grid(imgs[:nrow * nrow].view(-1, 1, 28, 28), nrow=nrow, padding=2, pad_value=1).permute(1, 2, 0)
    plt.figure(figsize=(6, 6)); plt.imshow(g.numpy(), cmap='gray'); plt.axis('off'); plt.title(title); plt.show()

class Generator(nn.Module):
    def __init__(self, z_dim=100):
        super(Generator, self).__init__()
        self.main = nn.Sequential(
            nn.Linear(z_dim, 256), nn.LeakyReLU(0.2),
            nn.Linear(256, 512), nn.BatchNorm1d(512), nn.LeakyReLU(0.2),
            nn.Linear(512, 1024), nn.BatchNorm1d(1024), nn.LeakyReLU(0.2),
            nn.Linear(1024, 784), nn.Tanh())
    def forward(self, x):
        return self.main(x)


class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        self.main = nn.Sequential(
            nn.Linear(784, 512), nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(256, 1), nn.Sigmoid())
    def forward(self, x):
        return self.main(x)


Z = 100
generator = Generator(Z).to(device)
discriminator = Discriminator().to(device)
print("G параметр:", sum(p.numel() for p in generator.parameters()), " D параметр:", sum(p.numel() for p in discriminator.parameters()))

GAN_EPOCHS = 30
loader = DataLoader(train_gan, batch_size=128, shuffle=True, drop_last=True)
criterion = nn.BCELoss()
opt_G = optim.Adam(generator.parameters(), lr=2e-4, betas=(0.5, 0.999))
opt_D = optim.Adam(discriminator.parameters(), lr=2e-4, betas=(0.5, 0.999))
fixed_z = torch.randn(100, Z, device=device)
g_hist, d_hist, dx_hist, dgz_hist, snapshots = [], [], [], [], {}
t0 = time.time()
for epoch in range(GAN_EPOCHS):
    gl, dl_, dx_, dgz_, n = 0, 0, 0, 0, 0
    for real, _ in loader:
        real = real.view(-1, 784).to(device); b = real.size(0)
        ones, zeros = torch.full((b, 1), 0.9, device=device), torch.zeros(b, 1, device=device)
        fake = generator(torch.randn(b, Z, device=device))
        d_real, d_fake = discriminator(real), discriminator(fake.detach())
        loss_D = criterion(d_real, ones) + criterion(d_fake, zeros)
        opt_D.zero_grad(); loss_D.backward(); opt_D.step()
        d_fake2 = discriminator(fake)
        loss_G = criterion(d_fake2, torch.ones(b, 1, device=device))
        opt_G.zero_grad(); loss_G.backward(); opt_G.step()
        gl += loss_G.item(); dl_ += loss_D.item(); dx_ += d_real.mean().item(); dgz_ += d_fake.mean().item(); n += 1
    g_hist.append(gl / n); d_hist.append(dl_ / n); dx_hist.append(dx_ / n); dgz_hist.append(dgz_ / n)
    if epoch + 1 in (1, 5, 15, GAN_EPOCHS):
        generator.eval()
        with torch.no_grad(): snapshots[epoch + 1] = generator(fixed_z).cpu()
        generator.train()
    if (epoch + 1) % 5 == 0 or epoch == 0:
        print(f"Эпох {epoch + 1:2d}/{GAN_EPOCHS}  loss_D={d_hist[-1]:.3f}  loss_G={g_hist[-1]:.3f}  D(x)={dx_hist[-1]:.2f}  D(G(z))={dgz_hist[-1]:.2f}  ({time.time() - t0:.0f} с)")
gan_time = time.time() - t0

fig, axes = plt.subplots(1, 4, figsize=(16, 4.3))
for a, (ep, im) in zip(axes, snapshots.items()):
    g = make_grid(((im[:36] + 1) / 2).view(-1, 1, 28, 28), nrow=6, pad_value=1).permute(1, 2, 0)
    a.imshow(g.numpy()); a.axis('off'); a.set_title(f"GAN — эпох {ep}")
plt.tight_layout(); plt.show()
fig, ax = plt.subplots(1, 2, figsize=(13, 3.8))
ax[0].plot(d_hist, label='Discriminator loss'); ax[0].plot(g_hist, label='Generator loss'); ax[0].legend(); ax[0].set_xlabel('эпох')
ax[1].plot(dx_hist, label='D(x) — бодит'); ax[1].plot(dgz_hist, label='D(G(z)) — хуурамч'); ax[1].legend(); ax[1].set_xlabel('эпох')
plt.show()

class VAE(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim):
        super(VAE, self).__init__()
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, latent_dim * 2))
        self.decoder = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, input_dim), nn.Sigmoid())
    def encode(self, x):
        h = self.encoder(x)
        return h[:, :self.latent_dim], h[:, self.latent_dim:]
    def reparameterize(self, mu, logvar):
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decoder(z), mu, logvar


def vae_loss(recon, x, mu, logvar):
    bce = F.binary_cross_entropy(recon, x, reduction='sum')
    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return bce, kld


vae = VAE(input_dim=784, hidden_dim=400, latent_dim=20).to(device)
opt_v = optim.Adam(vae.parameters(), lr=1e-3)
VAE_EPOCHS = 15
vloader = DataLoader(train_01, batch_size=128, shuffle=True)
vtest = DataLoader(test_01, batch_size=1000)
v_hist = []
t0 = time.time()
for epoch in range(VAE_EPOCHS):
    vae.train(); tb, tk, n = 0, 0, 0
    for x, _ in vloader:
        x = x.view(-1, 784).to(device)
        recon, mu, logvar = vae(x)
        bce, kld = vae_loss(recon, x, mu, logvar)
        loss = (bce + kld) / x.size(0)
        opt_v.zero_grad(); loss.backward(); opt_v.step()
        tb += bce.item(); tk += kld.item(); n += x.size(0)
    vae.eval(); te = 0
    with torch.no_grad():
        for x, _ in vtest:
            x = x.view(-1, 784).to(device); r, mu, lv = vae(x); b_, k_ = vae_loss(r, x, mu, lv); te += (b_ + k_).item()
    v_hist.append((tb / n, tk / n, te / len(test_01)))
    if (epoch + 1) % 3 == 0 or epoch == 0:
        print(f"Эпох {epoch + 1:2d}/{VAE_EPOCHS}  сэргээлт(BCE)={tb / n:.1f}  KL={tk / n:.1f}  test -ELBO={te / len(test_01):.1f}  ({time.time() - t0:.0f} с)")
vae_time = time.time() - t0

vae.eval()
x, _ = next(iter(vtest)); x = x[:10].view(-1, 784).to(device)
with torch.no_grad():
    r, _, _ = vae(x)
    vae_samples = vae.decoder(torch.randn(100, 20, device=device)).cpu()
fig, axes = plt.subplots(2, 10, figsize=(12, 2.7))
for i in range(10):
    axes[0, i].imshow(x[i].view(28, 28).cpu(), cmap='gray'); axes[1, i].imshow(r[i].view(28, 28).cpu(), cmap='gray')
    axes[0, i].axis('off'); axes[1, i].axis('off')
axes[0, 0].set_title('Оролт', loc='left'); axes[1, 0].set_title('VAE сэргээлт', loc='left'); plt.show()
show(vae_samples, 'VAE — N(0,I)-ээс үүсгэсэн шинэ цифрүүд')
with torch.no_grad():
    gan_samples = (generator.eval()(torch.randn(100, Z, device=device)).cpu() + 1) / 2
show(gan_samples, 'GAN — санамсаргүй шуугианаас үүсгэсэн шинэ цифрүүд')

with torch.no_grad():
    imgs, labels = next(iter(vtest))
    a = imgs[(labels == 1).nonzero()[0]].view(1, 784).to(device); b = imgs[(labels == 7).nonzero()[0]].view(1, 784).to(device)
    za, _ = vae.encode(a); zb, _ = vae.encode(b)
    ts = torch.linspace(0, 1, 10, device=device)[:, None]
    inter_v = vae.decoder(za * (1 - ts) + zb * ts).cpu()
    z1, z2 = torch.randn(1, Z, device=device), torch.randn(1, Z, device=device)
    inter_g = (generator(z1 * (1 - ts) + z2 * ts).cpu() + 1) / 2
fig, axes = plt.subplots(2, 10, figsize=(12, 2.7))
for i in range(10):
    axes[0, i].imshow(inter_v[i].view(28, 28), cmap='gray'); axes[1, i].imshow(inter_g[i].view(28, 28), cmap='gray')
    axes[0, i].axis('off'); axes[1, i].axis('off')
axes[0, 0].set_title('VAE: 1 → 7', loc='left'); axes[1, 0].set_title('GAN: z1 → z2', loc='left'); plt.show()

clf = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                    nn.Flatten(), nn.Linear(64 * 49, 128), nn.ReLU(), nn.Linear(128, 10)).to(device)
copt = optim.Adam(clf.parameters(), 1e-3)
for ep in range(2):
    for x, y in DataLoader(train_01, batch_size=128, shuffle=True):
        loss = F.cross_entropy(clf(x.to(device)), y.to(device)); copt.zero_grad(); loss.backward(); copt.step()
clf.eval()
with torch.no_grad():
    acc = np.mean([(clf(x.to(device)).argmax(1).cpu() == y).float().mean().item() for x, y in vtest])
print(f"Шүүгч ангилагчийн бодит test accuracy: {acc * 100:.2f}%")

@torch.no_grad()
def judge(imgs01):
    p = F.softmax(clf(imgs01.view(-1, 1, 28, 28).to(device)), 1).cpu()
    py = p.mean(0)
    is_score = torch.exp((p * (torch.log(p + 1e-12) - torch.log(py + 1e-12))).sum(1).mean()).item()
    counts = np.bincount(p.argmax(1).numpy(), minlength=10)
    return p.max(1).values.mean().item(), is_score, -(py * torch.log(py + 1e-12)).sum().item(), counts

with torch.no_grad():
    real_imgs = torch.cat([x for x, _ in vtest])[:5000]
    G5 = (generator(torch.randn(5000, Z, device=device)).cpu() + 1) / 2
    V5 = vae.decoder(torch.randn(5000, 20, device=device)).cpu()
import pandas as pd
rows = []
for name, imgs, t in [('Бодит MNIST', real_imgs, None), ('GAN', G5, gan_time), ('VAE', V5, vae_time)]:
    conf, iss, ent, counts = judge(imgs)
    rows.append([name, conf, iss, ent, None if t is None else round(t), counts.tolist()])
cmp = pd.DataFrame(rows, columns=['Эх үүсвэр', 'Ангилагчийн итгэл', 'IS маягийн оноо', 'Ангийн энтропи', 'Сургалтын хугацаа (с)', 'Анги бүрийн тоо (0–9)'])
cmp.round(3)

sharp = lambda im: (im.view(-1, 784).sub(0.5).abs() * 2).mean().item()
print(f"Пикселийн 'тод байдал' (0=саарал бүдэг, 1=хар/цагаан): бодит={sharp(real_imgs):.3f}  GAN={sharp(G5):.3f}  VAE={sharp(V5):.3f}")

from transformers import pipeline, set_seed

set_seed(42)
generator_llm = pipeline("text-generation", model="distilgpt2")
for prompt in ["Artificial intelligence will", "The history of Mongolia"]:
    output = generator_llm(prompt, max_new_tokens=40, num_return_sequences=2, do_sample=True, temperature=0.8)
    print(f"\n=== {prompt} ===")
    for o in output: print("-", o['generated_text'].replace("\n", " "))

mgen = pipeline("text-generation", model="ai-forever/mGPT")
output = mgen("Монголын түүхийн тухай", max_new_tokens=50, do_sample=True, temperature=0.7)
print(output[0]['generated_text'])

for temp in [0.2, 0.8, 1.5]:
    set_seed(0)
    out = generator_llm("Machine learning is", max_new_tokens=30, do_sample=True, temperature=temp)
    print(f"temperature={temp}: {out[0]['generated_text']!r}")
