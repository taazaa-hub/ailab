print("1. Семантик сүлжээ")

semantic_network = {
    "Бор шувуу": {"бол": "шувуу", "нисч": "чадна"},
    "Оцон шувуу": {"бол": "шувуу", "нисч": "чадахгүй"},
    "шувуу": {"бол": "амьтан"},
    "Нохой": {"бол": "амьтан", "хуцаж": "чадна"},
    "амьтан": {"амьсгалж": "чадна"}
}

for entity, relations in semantic_network.items():
    print(f"{entity}: {relations}")

name = "Бор шувуу"
current = name
while current in semantic_network and "бол" in semantic_network[current]:
    current = semantic_network[current]["бол"]
    print(name, "бол", current)

print()

print("2. Дүрэмд суурилсан мэдлэг")

def action_based_on_weather(weather_condition):
    if weather_condition == "Бороо орж байна":
        return "Шүхрээ аваарай."
    elif weather_condition == "Хүйтэн байна":
        return "Хүрмээ өмсөөрэй."
    elif weather_condition == "Цас орж байна":
        return "Гутлаа сайн өмсөөрэй."
    elif weather_condition == "Халуун байна":
        return "Ус их уугаарай."
    else:
        return "Өдрөө сайхан өнгөрүүлээрэй!"

print(action_based_on_weather("Бороо орж байна"))
print(action_based_on_weather("Хүйтэн байна"))
print(action_based_on_weather("Цас орж байна"))
print(action_based_on_weather("Халуун байна"))
print(action_based_on_weather("Нарлаг байна"))

print()

print("3. Фрейм")

class Dog:
    def __init__(self):
        self.type = "Амьтан"
        self.sound = "хуцаж"
        self.legs = 4

    def describe(self):
        return f"Би бол {self.type}, Би {self.sound} чадна, бас би {self.legs} хөлтэй."

class Cat:
    def __init__(self):
        self.type = "Амьтан"
        self.sound = "мияаглаж"
        self.legs = 4

    def describe(self):
        return f"Би бол {self.type}, Би {self.sound} чадна, бас би {self.legs} хөлтэй."

dog = Dog()
cat = Cat()
print(dog.describe())
print(cat.describe())

print()

print("4. Үл хамаарах тохиолдол")

class Bird:
    def __init__(self, name, can_fly=True):
        self.name = name
        self.can_fly = can_fly

    def flight_ability(self):
        if self.can_fly:
            return f"{self.name} нисч чадна."
        else:
            return f"{self.name} нисч чадахгүй."

sparrow = Bird("Бор шувуу")
eagle = Bird("Бүргэд")
penguin = Bird("Оцон шувуу", can_fly=False)
ostrich = Bird("Тэмээн хяруул", can_fly=False)

print(sparrow.flight_ability())
print(eagle.flight_ability())
print(penguin.flight_ability())
print(ostrich.flight_ability())
