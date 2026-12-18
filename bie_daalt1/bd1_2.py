def read_list(prompt):
    while True:
        try:
            numbers = [float(x) for x in input(prompt).replace(",", " ").split()]
        except ValueError:
            print("Зөвхөн тоо оруулна уу!")
            continue
        if numbers:
            return numbers
        print("Дор хаяж нэг тоо оруулна уу!")


def average(numbers):
    total = 0
    for x in numbers:
        total += x
    return total / len(numbers)


numbers = read_list("Массивын элементүүд (зайгаар тусгаарлана): ")
print("Массив:", numbers)
print(f"Дундаж: {average(numbers):.2f}")
