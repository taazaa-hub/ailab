import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from common import DEVICE, batches, folder, load_mnist, save_grid


class VAE(nn.Module):
    def __init__(self, input_dim=784, hidden_dim=400, latent_dim=20):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim * 2),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, x):
        mu, logvar = self.encoder(x).chunk(2, dim=1)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decoder(z), mu, logvar


def vae_loss(logits, x, mu, logvar):
    reconstruction = F.binary_cross_entropy_with_logits(logits, x, reduction="sum") / len(x)
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / len(x)
    return reconstruction, kl


def train(epochs=30, batch_size=128):
    torch.manual_seed(42)
    x_train = load_mnist()[0]
    vae = VAE().to(DEVICE)
    optimizer = optim.Adam(vae.parameters(), lr=1e-3)
    history = {"reconstruction": [], "kl": []}

    for epoch in range(1, epochs + 1):
        reconstruction_total, kl_total, steps = 0, 0, 0
        for x in batches(x_train, batch_size):
            logits, mu, logvar = vae(x)
            reconstruction, kl = vae_loss(logits, x, mu, logvar)
            optimizer.zero_grad()
            (reconstruction + kl).backward()
            optimizer.step()
            reconstruction_total += reconstruction.item()
            kl_total += kl.item()
            steps += 1
        history["reconstruction"].append(reconstruction_total / steps)
        history["kl"].append(kl_total / steps)
        print(f"Epoch {epoch}/{epochs}: сэргээлт = {history['reconstruction'][-1]:.2f}, KL = {history['kl'][-1]:.2f}", flush=True)
    return vae, history


@torch.no_grad()
def generate(vae, count):
    vae.eval()
    return torch.sigmoid(vae.decoder(torch.randn(count, vae.latent_dim, device=DEVICE)))


if __name__ == "__main__":
    vae, history = train()
    torch.save(vae.state_dict(), folder / "vae.pt")
    save_grid(generate(vae, 64), folder / "bd3_2_vae.png", "VAE-ээр үүсгэсэн цифрүүд")

    x_test = load_mnist(train=False)[0][:8]
    with torch.no_grad():
        restored = torch.sigmoid(vae(x_test)[0])
    save_grid(torch.cat([x_test, restored]), folder / "bd3_2_vae_sergeelt.png", "Дээр: жинхэнэ, доор: VAE-ийн сэргээлт")

    plt.figure(figsize=(8, 4))
    plt.plot(history["reconstruction"], label="Сэргээлтийн алдаа")
    plt.plot(history["kl"], label="KL алдаа")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("VAE сургалтын алдаа")
    plt.legend()
    plt.tight_layout()
    plt.savefig(folder / "bd3_2_vae_loss.png", dpi=120)
    plt.show()
