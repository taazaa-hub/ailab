import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

from common import DEVICE, batches, folder, load_mnist, save_grid

NOISE_DIM = 100


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.main = nn.Sequential(
            nn.Linear(NOISE_DIM, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 784),
            nn.Tanh(),
        )

    def forward(self, x):
        return self.main(x)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.main = nn.Sequential(
            nn.Linear(784, 512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.main(x)


def train(epochs=30, batch_size=128):
    torch.manual_seed(42)
    x_train = load_mnist()[0] * 2 - 1
    generator = Generator().to(DEVICE)
    discriminator = Discriminator().to(DEVICE)
    g_optimizer = optim.Adam(generator.parameters(), lr=2e-4, betas=(0.5, 0.999))
    d_optimizer = optim.Adam(discriminator.parameters(), lr=2e-4, betas=(0.5, 0.999))
    criterion = nn.BCELoss()
    real_label = torch.full((batch_size, 1), 0.9, device=DEVICE)
    fake_label = torch.zeros(batch_size, 1, device=DEVICE)
    true_label = torch.ones(batch_size, 1, device=DEVICE)
    history = {"g": [], "d": []}

    for epoch in range(1, epochs + 1):
        g_total, d_total, steps = 0, 0, 0
        for real in batches(x_train, batch_size):
            fake = generator(torch.randn(batch_size, NOISE_DIM, device=DEVICE))

            d_loss = criterion(discriminator(real), real_label) + criterion(discriminator(fake.detach()), fake_label)
            d_optimizer.zero_grad()
            d_loss.backward()
            d_optimizer.step()

            g_loss = criterion(discriminator(fake), true_label)
            g_optimizer.zero_grad()
            g_loss.backward()
            g_optimizer.step()

            g_total += g_loss.item()
            d_total += d_loss.item()
            steps += 1
        history["g"].append(g_total / steps)
        history["d"].append(d_total / steps)
        print(f"Epoch {epoch}/{epochs}: G loss = {history['g'][-1]:.3f}, D loss = {history['d'][-1]:.3f}", flush=True)
    return generator, history


@torch.no_grad()
def generate(generator, count):
    generator.eval()
    return (generator(torch.randn(count, NOISE_DIM, device=DEVICE)) + 1) / 2


if __name__ == "__main__":
    generator, history = train()
    torch.save(generator.state_dict(), folder / "gan_generator.pt")
    save_grid(generate(generator, 64), folder / "bd3_1_gan.png", "GAN-аар үүсгэсэн цифрүүд")

    plt.figure(figsize=(8, 4))
    plt.plot(history["g"], label="Generator")
    plt.plot(history["d"], label="Discriminator")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("GAN сургалтын алдаа")
    plt.legend()
    plt.tight_layout()
    plt.savefig(folder / "bd3_1_gan_loss.png", dpi=120)
    plt.show()
