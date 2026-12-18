from functools import lru_cache


def fib_loop(n):
    sequence = [0, 1]
    while len(sequence) <= n:
        sequence.append(sequence[-1] + sequence[-2])
    return sequence[:n + 1]


@lru_cache(maxsize=None)
def fib_recursive(n):
    if n < 2:
        return n
    return fib_recursive(n - 1) + fib_recursive(n - 2)


while True:
    try:
        n = int(input("N (0-300): "))
    except ValueError:
        print("Бүхэл тоо оруулна уу!")
        continue
    if 0 <= n <= 300:
        break
    print("0-300 хооронд тоо оруулна уу!")

sequence = fib_loop(n)
print("Дараалал:", sequence)
print(f"Давталтаар:  F({n}) = {sequence[n]}")
print(f"Рекурсээр:   F({n}) = {fib_recursive(n)}")
