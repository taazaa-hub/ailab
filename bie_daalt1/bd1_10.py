import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

folder = Path(__file__).parent

with open(folder / "students.json", encoding="utf-8") as file:
    students = json.load(file)["students"]

df = pd.DataFrame([{"name": s["name"], "major": s["major"], **s["scores"]} for s in students])
long_df = df.melt(id_vars=["name", "major"], var_name="subject", value_name="score")

sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(13, 9))

x = np.linspace(0, 2 * np.pi, 200)
axes[0, 0].plot(x, np.sin(x), label="sin(x)")
axes[0, 0].plot(x, np.cos(x), label="cos(x)", linestyle="--")
axes[0, 0].set_title("matplotlib: шугаман график")
axes[0, 0].set_xlabel("x")
axes[0, 0].set_ylabel("y")
axes[0, 0].legend()

axes[0, 1].scatter(df["math"], df["ai"], s=80)
for _, row in df.iterrows():
    axes[0, 1].annotate(row["name"], (row["math"], row["ai"]), xytext=(6, -10), textcoords="offset points")
axes[0, 1].set_title("matplotlib: математик ба AI дүнгийн хамаарал")
axes[0, 1].set_xlabel("Математик")
axes[0, 1].set_ylabel("AI")
axes[0, 1].margins(0.12)

sns.barplot(data=long_df, x="name", y="score", hue="subject", ax=axes[1, 0])
axes[1, 0].set_title("seaborn: оюутнуудын дүн")
axes[1, 0].set_xlabel("")
axes[1, 0].set_ylabel("Оноо")
axes[1, 0].set_ylim(0, 115)
axes[1, 0].legend(title="", ncol=3, loc="upper center")

sns.heatmap(df.set_index("name")[["math", "python", "ai"]], annot=True, fmt="d", cmap="Blues", ax=axes[1, 1])
axes[1, 1].set_title("seaborn: дүнгийн дулааны зураг")
axes[1, 1].set_ylabel("")

fig.tight_layout()
fig.savefig(folder / "bd1_10_grafik.png", dpi=120)
print("Графикийг bd1_10_grafik.png файлд хадгаллаа.")
plt.show()
