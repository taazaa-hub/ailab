def action_based_on_weather(weather_condition):
    if weather_condition == "Бороо орж байна":
        return "Шүхрээ аваарай."
    elif weather_condition == "Хүйтэн байна":
        return "Хүрмээ өмсөөрэй."
    else:
        return "Өдрөө сайхан өнгөрүүлээрэй!"
print(action_based_on_weather("Бороо орж байна"))
print(action_based_on_weather("Хүйтэн байна"))
print(action_based_on_weather("Нарлаг байна"))
