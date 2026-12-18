def linear_search(items, target):
    positions = []
    for index, item in enumerate(items):
        if item == target:
            positions.append(index)
    return positions


items = input("Жагсаалт (зайгаар тусгаарлана): ").split()
target = input("Хайх элемент: ").strip()

positions = linear_search(items, target)

if positions:
    print(f"'{target}' олдлоо. Индекс: {positions}, давтамж: {len(positions)}")
else:
    print(f"'{target}' жагсаалтад байхгүй байна.")
