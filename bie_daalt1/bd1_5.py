even = []
odd = []

for number in range(1, 101):
    print(number, end=" ")
    if number % 2 == 0:
        even.append(number)
    else:
        odd.append(number)

print("\n")
print(f"Тэгш тоо ({len(even)}):", even)
print()
print(f"Сондгой тоо ({len(odd)}):", odd)
