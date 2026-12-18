from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
import requests
from langchain.agents import create_agent
from langchain_core.tools import tool

from local_llm import LocalChatModel

folder = Path(__file__).parent
WIKI_URL = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "student-langchain-agent/1.0"}

df = pd.read_csv(folder / "titanic.csv")
survival_model = joblib.load(folder / "titanic_model.joblib")


@tool(description="Search Wikipedia for history, people, places or general knowledge. Input is a short search query.")
def search_wikipedia(query: str) -> str:
    try:
        response = requests.get(WIKI_URL, headers=HEADERS, timeout=20, params={
            "action": "query", "format": "json", "generator": "search", "gsrsearch": query, "gsrlimit": 2,
            "prop": "extracts", "exintro": 1, "explaintext": 1, "exchars": 700})
        response.raise_for_status()
        pages = response.json().get("query", {}).get("pages", {})
    except requests.RequestException as error:
        return f"Search failed: {error}"
    if not pages:
        return "No results."
    ordered = sorted(pages.values(), key=lambda page: page["index"])
    return "\n\n".join(f"{page['title']}: {page.get('extract', '')}" for page in ordered)


@tool(description="Get the real survival rate and passenger count of the Titanic dataset, grouped by one column.")
def titanic_statistics(group_by: Literal["Sex", "Pclass", "Embarked"]) -> str:
    table = df.groupby(group_by)["Survived"].agg(["mean", "count"])
    return "\n".join(f"{group_by}={key}: survival rate {row['mean']:.1%}, passengers {int(row['count'])}"
                     for key, row in table.iterrows())


@tool(description="Predict with the trained machine learning model whether one Titanic passenger would survive.")
def predict_survival(sex: Literal["male", "female"], age: float, pclass: Literal[1, 2, 3]) -> str:
    fare = df.loc[df["Pclass"] == int(pclass), "Fare"].median()
    passenger = pd.DataFrame([{"Age": float(age), "Fare": fare, "FamilySize": 1, "IsAlone": 1,
                               "Pclass": int(pclass), "Sex": sex, "Embarked": "S"}])
    probability = survival_model.predict_proba(passenger)[0, 1]
    verdict = "survives" if probability >= 0.5 else "does not survive"
    return f"Survival probability {probability:.1%}: the passenger {verdict}."


SYSTEM_PROMPT = (
    "You are a research and data analysis agent. Always call a tool to get facts before answering. "
    "Use search_wikipedia for history and general knowledge, titanic_statistics for dataset statistics, "
    "and predict_survival for a single passenger. Answer in two or three sentences using only the tool results."
)

TASKS = [
    "Research the history of the Mongol Empire: who founded it and when?",
    "What was the survival rate of men and women on the Titanic?",
    "Would a 25 year old woman travelling in first class survive the Titanic?",
    "Would a 40 year old man travelling in third class survive the Titanic?",
]


def run(agent, question):
    print("\n" + "=" * 80)
    print("Даалгавар:", question)
    used = []
    for step in agent.stream({"messages": [("user", question)]}, {"recursion_limit": 10}, stream_mode="updates"):
        for update in step.values():
            for message in update["messages"]:
                for call in getattr(message, "tool_calls", []):
                    used.append(call["name"])
                    print(f"  -> Хэрэгсэл: {call['name']}({call['args']})")
                if message.type == "tool":
                    print("  <- Үр дүн:", message.content[:250].replace("\n", " | "))
                elif message.content and not message.tool_calls:
                    print("Хариулт:", message.content)
    return used


if __name__ == "__main__":
    print("Загварыг ачаалж байна...")
    agent = create_agent(LocalChatModel(), [search_wikipedia, titanic_statistics, predict_survival],
                         system_prompt=SYSTEM_PROMPT)
    expected = ["search_wikipedia", "titanic_statistics", "predict_survival", "predict_survival"]
    correct = sum(name in run(agent, task) for task, name in zip(TASKS, expected))
    print(f"\nЗөв хэрэгсэл сонгосон: {correct}/{len(TASKS)}")

    try:
        while question := input("\nАсуулт (гарах бол Enter): ").strip():
            run(agent, question)
    except EOFError:
        pass
