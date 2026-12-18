import json
import math
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

from common import folder

MODELS = {
    "GPT-2": "openai-community/gpt2",
    "SmolLM2 (Llama архитектур)": "HuggingFaceTB/SmolLM2-135M-Instruct",
    "Qwen2.5-1.5B": "Qwen/Qwen2.5-1.5B-Instruct",
}

PROMPTS = {
    "Англи": "The history of Mongolia begins with",
    "Монгол": "Монголын түүхийн тухай",
}

REFERENCE = {
    "Англи": "Genghis Khan founded the Mongol Empire in 1206 and united the nomadic tribes of the steppe.",
    "Монгол": "Чингис хаан 1206 онд Их Монгол Улсыг байгуулж, нүүдэлчин аймгуудыг нэгтгэсэн.",
}


def bits_per_character(model, tokenizer, text):
    ids = tokenizer(text, return_tensors="pt")["input_ids"]
    with torch.no_grad():
        loss = model(ids, labels=ids).loss.item()
    return loss * (ids.shape[1] - 1) / math.log(2) / len(text)


results = {}
for name, model_id in MODELS.items():
    print("\n" + "=" * 80)
    print(name, "-", model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    generator = pipeline("text-generation", model=model, tokenizer=tokenizer)

    generated_tokens, seconds, texts = 0, 0, {}
    for language, prompt in PROMPTS.items():
        torch.manual_seed(42)
        start = time.perf_counter()
        output = generator(prompt, max_new_tokens=60, do_sample=True, temperature=0.7, top_p=0.9,
                           repetition_penalty=1.2, pad_token_id=tokenizer.eos_token_id)[0]["generated_text"]
        seconds += time.perf_counter() - start
        generated_tokens += len(tokenizer(output)["input_ids"]) - len(tokenizer(prompt)["input_ids"])
        texts[language] = output
        print(f"\n[{language}] {output}")

    results[name] = {
        "parameters_million": round(model.num_parameters() / 1e6, 1),
        "tokens_per_second": round(generated_tokens / seconds, 1),
        "bits_per_character": {k: round(bits_per_character(model, tokenizer, v), 2) for k, v in REFERENCE.items()},
        "tokens_in_mongolian_text": len(tokenizer(REFERENCE["Монгол"])["input_ids"]),
        "texts": texts,
    }

print("\n" + "=" * 80)
print(f"{'Загвар':<28}{'Параметр (сая)':>15}{'Токен/сек':>11}{'Англи':>8}{'Монгол':>8}{'МН токен':>10}")
for name, r in results.items():
    bits = r["bits_per_character"]
    print(f"{name:<28}{r['parameters_million']:>15}{r['tokens_per_second']:>11}{bits['Англи']:>8}{bits['Монгол']:>8}"
          f"{r['tokens_in_mongolian_text']:>10}")
print("Англи, Монгол багана: нэг тэмдэгтэд ногдох бит (бага байх тусам сайн)")

with open(folder / "llm_results.json", "w", encoding="utf-8") as file:
    json.dump(results, file, ensure_ascii=False, indent=2)
