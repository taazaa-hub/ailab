semantic_network = {
    "Бор шувуу": {"бол": "шувуу", "нисч": "чадна"},
    "шувуу": {"бол": "амьтан"}
}

for entity, relations in semantic_network.items():
    print(f"{entity}: {relations}")
