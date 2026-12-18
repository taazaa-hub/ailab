class Dog:
    def __init__(self):
        self.type = "Амьтан"
        self.sound = "хуцаж"
        self.legs = 4

    def describe(self):
        return f"Би бол {self.type}, Би {self.sound} чадна, бас би {self.legs} хөлтэй."

dog = Dog()

print(dog.describe())
