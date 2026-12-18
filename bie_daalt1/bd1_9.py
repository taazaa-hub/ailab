import re


def count_words(text):
    words = re.findall(r"\w+(?:[-']\w+)*", text.lower())
    frequency = {}
    for word in words:
        frequency[word] = frequency.get(word, 0) + 1
    return len(words), frequency


text = input("Текст оруулна уу: ")
total, frequency = count_words(text)

print("Нийт үгийн тоо:", total)
print("Давтагдаагүй үгийн тоо:", len(frequency))
for word, count in sorted(frequency.items(), key=lambda item: -item[1]):
    print(f"  {word}: {count}")
