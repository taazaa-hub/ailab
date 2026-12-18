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
penguin = Bird("Оцон шувуу", can_fly=False)

print(sparrow.flight_ability())
print(penguin.flight_ability())
