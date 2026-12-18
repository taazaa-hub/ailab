from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torchvision import datasets

folder = Path(__file__).parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_mnist(train=True):
    data = datasets.MNIST(folder / "data", train=train, download=True)
    return data.data.float().div(255).view(-1, 784).to(DEVICE), data.targets.to(DEVICE)


def batches(x, batch_size):
    order = torch.randperm(len(x), device=x.device)
    for start in range(0, len(x) - batch_size + 1, batch_size):
        yield x[order[start:start + batch_size]]


def save_grid(images, path, title, columns=8):
    images = images.detach().cpu().view(-1, 28, 28)
    rows = len(images) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(columns, rows + 0.6))
    for image, ax in zip(images, axes.flat):
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
