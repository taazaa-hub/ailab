import json
from pathlib import Path

folder = Path(__file__).parent

with open(folder / "students.json", encoding="utf-8") as file:
    data = json.load(file)

students = data["students"]
for student in students:
    scores = student["scores"].values()
    student["average"] = round(sum(scores) / len(scores), 2)

print(f"Сургууль: {data['school']}, хичээл: {data['course']}")
print(f"Оюутны тоо: {len(students)}\n")

for student in sorted(students, key=lambda s: s["average"], reverse=True):
    print(f"{student['name']:<10} {student['major']:<22} дундаж: {student['average']}")

best = max(students, key=lambda s: s["average"])
print(f"\nХамгийн өндөр дүнтэй: {best['name']} ({best['average']})")

print("\nХичээл тус бүрийн дундаж:")
for subject in students[0]["scores"]:
    mean = sum(s["scores"][subject] for s in students) / len(students)
    print(f"  {subject}: {mean:.2f}")

by_major = {}
for student in students:
    by_major.setdefault(student["major"], []).append(student["name"])

print("\nМэргэжлээр:")
for major, names in by_major.items():
    print(f"  {major}: {', '.join(names)}")

passed = [s for s in students if s["average"] >= 70]
with open(folder / "result.json", "w", encoding="utf-8") as file:
    json.dump(passed, file, ensure_ascii=False, indent=2)

print(f"\n70-аас дээш дундажтай {len(passed)} оюутныг result.json файлд хадгаллаа.")
