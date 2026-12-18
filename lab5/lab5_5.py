import time
from lab5_algorithms import bfs, ucs, gbfs, a_star

tests = []

tests.append(("Граф 1 (Дасгал 1, 1-р зураг)", {
    "S": [("A", 4), ("B", 10)], "A": [("B", 3)], "B": [("D", 6), ("C", 10)],
    "D": [("D", 10)], "C": [("G1", 6), ("G2", 5)], "G1": [], "G2": []},
    {"S": 21, "A": 18, "B": 15, "C": 5, "D": 4, "G1": 0, "G2": 0}, "S", {"G1", "G2"}))

tests.append(("Граф 2 (Дасгал 4, 4-р зураг)", {
    "S": [("A", 20), ("B", 5)], "A": [("A", 100), ("G1", 30), ("G2", 26)],
    "B": [("A", 14), ("B", 100)], "G1": [], "G2": []},
    {"S": 20, "A": 24, "B": 21, "G1": 0, "G2": 0}, "S", {"G1", "G2"}))

tests.append(("Граф 3 (өөрийн граф)", {
    "S": [("A", 2), ("B", 3)], "A": [("C", 5), ("D", 1)], "B": [("D", 2), ("E", 6)],
    "C": [("G", 3)], "D": [("C", 1), ("G", 7)], "E": [("G", 4)], "G": []},
    {"S": 6, "A": 4, "B": 3, "C": 3, "D": 3, "E": 2, "G": 0}, "S", {"G"}))

tests.append(("Граф 4 (зам байхгүй)", {
    "S": [("A", 1)], "A": [("S", 1)], "X": [("G", 1)], "G": []},
    {"S": 2, "A": 1, "X": 1, "G": 0}, "S", {"G"}))

N = 5000
for title, g, h, start, goals in tests:
    print("=" * 70)
    print(title)
    algos = {
        "BFS":  lambda: bfs(g, start, goals),
        "UCS":  lambda: ucs(g, start, goals),
        "GBFS": lambda: gbfs(g, start, goals, h),
        "A*":   lambda: a_star(g, start, goals, h),
    }
    for name, run in algos.items():
        r = run()
        t0 = time.perf_counter()
        for _ in range(N):
            run()
        us = (time.perf_counter() - t0) / N * 1e6
        path = " -> ".join(r["path"]) if r["path"] else "None"
        cost = r["cost"] if r["path"] else "-"
        print(f"{name:<5} өргөтгөсөн={r['expanded']:<2} өртөг={cost!s:<4} {us:6.2f} мкс  зам: {path}")
        print(f"      дараалал: {' -> '.join(r['order'])}")
