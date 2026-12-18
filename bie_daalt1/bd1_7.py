def multiplication_table(n):
    table = []
    for i in range(1, n + 1):
        row = []
        for j in range(1, n + 1):
            row.append(i * j)
        table.append(row)
    return table


while True:
    try:
        n = int(input("Хүснэгтийн хэмжээ N (1-30): "))
    except ValueError:
        print("Бүхэл тоо оруулна уу!")
        continue
    if 1 <= n <= 30:
        break
    print("1-30 хооронд тоо оруулна уу!")

width = len(str(n * n)) + 1

print(" " * width + " |" + "".join(f"{j:>{width}}" for j in range(1, n + 1)))
print("-" * (width + 2 + width * n))
for i, row in enumerate(multiplication_table(n), start=1):
    print(f"{i:>{width}} |" + "".join(f"{value:>{width}}" for value in row))
