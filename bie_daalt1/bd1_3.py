import random

LOW, HIGH = 1, 100

secret = random.randint(LOW, HIGH)
attempts = 0
guess = None

print(f"{LOW}-ээс {HIGH} хүртэлх тоо бодлоо. Таагаарай!")

while guess != secret:
    try:
        guess = int(input("Таны таамаг: "))
    except ValueError:
        print("Бүхэл тоо оруулна уу!")
        continue
    if guess < LOW or guess > HIGH:
        print(f"{LOW}-{HIGH} хооронд тоо оруулна уу!")
        continue
    attempts += 1
    if guess < secret:
        print("Хэт бага!")
    elif guess > secret:
        print("Хэт их!")

print(f"Зөв! Тоо нь {secret} байлаа. Оролдлого: {attempts}")
