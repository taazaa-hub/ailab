import json
from typing import Literal

import torch
from langchain.agents import create_agent
from langchain_core.tools import tool

import bd3_1_gan as gan
import bd3_2_vae as vae_module
from common import DEVICE, folder, save_grid
from local_llm import LocalChatModel


@tool(description="Generate new handwritten digit images with a trained GAN or VAE model and save them to a PNG file.")
def generate_digits(model: Literal["GAN", "VAE"], count: int = 16) -> str:
    count = max(8, min(int(count), 64)) // 8 * 8
    if model == "GAN":
        network = gan.Generator().to(DEVICE)
        network.load_state_dict(torch.load(folder / "gan_generator.pt", map_location=DEVICE))
        images = gan.generate(network, count)
    else:
        network = vae_module.VAE().to(DEVICE)
        network.load_state_dict(torch.load(folder / "vae.pt", map_location=DEVICE))
        images = vae_module.generate(network, count)
    path = folder / f"agent_{model.lower()}.png"
    save_grid(images, path, f"Агентын үүсгэсэн зураг: {model}")
    return f"Saved {count} images to {path.name}."


@tool(description="Get measured quality scores that compare the GAN and VAE models.")
def compare_models() -> str:
    with open(folder / "results.json", encoding="utf-8") as file:
        scores = json.load(file)["generated"]
    lines = [f"{name}: Frechet distance {scores[name]['frechet']:.2f}, precision {scores[name]['precision']:.3f}, "
             f"recall {scores[name]['recall']:.3f}" for name in ("GAN", "VAE")]
    best = min(("GAN", "VAE"), key=lambda name: scores[name]["frechet"])
    return "\n".join(lines) + f"\nLower Frechet distance is better, so {best} is better overall."


SYSTEM_PROMPT = (
    "You control image generation models. Use generate_digits to create images and compare_models to get scores. "
    "Always call a tool first, then answer in one or two sentences using only the tool results."
)

TASKS = [
    "Create 16 digit images with the GAN model.",
    "Create 24 digit images with the VAE model.",
    "Which model is better, GAN or VAE?",
]

print("Загварыг ачаалж байна...")
agent = create_agent(LocalChatModel(), [generate_digits, compare_models], system_prompt=SYSTEM_PROMPT)

for task in TASKS:
    print("\n" + "=" * 80)
    print("Даалгавар:", task)
    result = agent.invoke({"messages": [("user", task)]}, {"recursion_limit": 10})
    for message in result["messages"][1:]:
        for call in getattr(message, "tool_calls", []):
            print(f"  -> Хэрэгсэл: {call['name']}({call['args']})")
        if message.type == "tool":
            print("  <- Үр дүн:", message.content.replace("\n", " | "))
        elif message.content and not message.tool_calls:
            print("Хариулт:", message.content)
