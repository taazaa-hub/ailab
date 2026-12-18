import json

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import accuracy_score, precision_score, recall_score

import bd3_1_gan as gan
import bd3_2_vae as vae_module
from common import DEVICE, folder, load_mnist

SAMPLES = 5000


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 7 * 7, 64), nn.ReLU(),
        )
        self.head = nn.Linear(64, 10)

    def forward(self, x):
        return self.head(self.features(x.view(-1, 1, 28, 28)))


def train_classifier(x, y, epochs=3, batch_size=128):
    model = Classifier().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        for index in torch.randperm(len(x), device=DEVICE).split(batch_size):
            loss = F.cross_entropy(model(x[index]), y[index])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval()


def frechet_distance(a, b):
    a, b = a.double(), b.double()
    cov_a, cov_b = torch.cov(a.T), torch.cov(b.T)
    eigenvalues = torch.linalg.eigvals(cov_a @ cov_b).real.clamp(min=0)
    distance = (a.mean(0) - b.mean(0)).pow(2).sum() + cov_a.trace() + cov_b.trace() - 2 * eigenvalues.sqrt().sum()
    return distance.item()


def coverage(reference, samples, k=3):
    radius = torch.cdist(reference, reference).kthvalue(k + 1, dim=1).values
    return (torch.cdist(samples, reference) <= radius).any(dim=1).float().mean().item()


@torch.no_grad()
def evaluate(model, images, real_features):
    features = model.features(images.view(-1, 1, 28, 28))
    probability = model.head(features).softmax(dim=1)
    share = torch.bincount(probability.argmax(dim=1), minlength=10) / len(images)
    entropy = -(share * share.clamp(min=1e-12).log()).sum() / torch.log(torch.tensor(10.0))
    return {
        "confidence": probability.max(dim=1).values.mean().item(),
        "frechet": frechet_distance(features, real_features),
        "precision": coverage(real_features, features),
        "recall": coverage(features, real_features),
        "class_balance": entropy.item(),
        "class_share": [round(value, 3) for value in share.tolist()],
    }


torch.manual_seed(42)
x_train, y_train = load_mnist()
x_test, y_test = load_mnist(train=False)
order = torch.randperm(len(x_test), device=DEVICE)
x_test, y_test = x_test[order], y_test[order]

classifier = train_classifier(x_train, y_train)
with torch.no_grad():
    predicted = classifier(x_test).argmax(dim=1).cpu()
    real_features = classifier.features(x_test[:SAMPLES].view(-1, 1, 28, 28))
y_true = y_test.cpu()
classifier_scores = {
    "accuracy": accuracy_score(y_true, predicted),
    "precision": precision_score(y_true, predicted, average="macro"),
    "recall": recall_score(y_true, predicted, average="macro"),
}
print("Үнэлгээний CNN ангилагч (MNIST тест):", {k: round(v, 4) for k, v in classifier_scores.items()})

generator = gan.Generator().to(DEVICE)
generator.load_state_dict(torch.load(folder / "gan_generator.pt", map_location=DEVICE))
vae = vae_module.VAE().to(DEVICE)
vae.load_state_dict(torch.load(folder / "vae.pt", map_location=DEVICE))

images = {
    "Жинхэнэ MNIST": x_test[SAMPLES:],
    "GAN": gan.generate(generator, SAMPLES),
    "VAE": vae_module.generate(vae, SAMPLES),
}
scores = {name: evaluate(classifier, x, real_features) for name, x in images.items()}

print(f"\n{'':<15}{'Итгэлцэл':>10}{'Fréchet':>10}{'Precision':>11}{'Recall':>9}{'Тэнцвэр':>10}")
for name, s in scores.items():
    print(f"{name:<15}{s['confidence']:>10.3f}{s['frechet']:>10.2f}{s['precision']:>11.3f}{s['recall']:>9.3f}{s['class_balance']:>10.3f}")

with open(folder / "results.json", "w", encoding="utf-8") as file:
    json.dump({"classifier": classifier_scores, "generated": scores}, file, ensure_ascii=False, indent=2)

fig, axes = plt.subplots(3, 10, figsize=(11, 4))
for row, (name, x) in zip(axes, images.items()):
    for ax, image in zip(row, x[:10].cpu()):
        ax.imshow(image.view(28, 28), cmap="gray", vmin=0, vmax=1)
        ax.set_xticks([])
        ax.set_yticks([])
    row[0].set_ylabel(name, rotation=0, ha="right", va="center")
fig.suptitle("Жинхэнэ өгөгдөл, GAN, VAE")
fig.tight_layout()
fig.savefig(folder / "bd3_3_compare.png", dpi=120)
plt.show()
