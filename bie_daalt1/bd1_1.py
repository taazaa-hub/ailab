def read_number(prompt):
    while True:
        try:
            return float(input(prompt))
        except ValueError:
            print("Зөвхөн тоо оруулна уу!")


a = read_number("1-р тоо: ")
b = read_number("2-р тоо: ")

print(f"Нийлбэр: {a} + {b} = {a + b:g}")
print(f"Ялгавар: {a} - {b} = {a - b:g}")
print(f"Үржвэр:  {a} * {b} = {a * b:g}")
