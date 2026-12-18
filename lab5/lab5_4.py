import time
from lab5_algorithms import bfs, ucs, gbfs, a_star


graph = {
    "S": [("A", 4), ("B", 10)], "A": [("B", 3)], "B": [("D", 6), ("C", 10)],
    "D": [("D", 10)], "C": [("G1", 6), ("G2", 5)], "G1": [], "G2": [],
}
h = {"S": 21, "A": 18, "B": 15, "C": 5, "D": 4, "G1": 0, "G2": 0}
goals = {"G1", "G2"}

algos = {
    "BFS":  lambda: bfs(graph, "S", goals),
    "UCS":  lambda: ucs(graph, "S", goals),
    "GBFS": lambda: gbfs(graph, "S", goals, h),
    "A*":   lambda: a_star(graph, "S", goals, h),
}

N = 20000
print(f"{'Алг.':<6}{'Өргөтгөсөн':<12}{'Зам':<26}{'Өртөг':<7}{'Хугацаа (мкс)'}")
for name, run in algos.items():
    r = run()
    t0 = time.perf_counter()
    for _ in range(N):
        run()
    us = (time.perf_counter() - t0) / N * 1e6
    print(f"{name:<6}{r['expanded']:<12}{' -> '.join(r['path']):<26}{r['cost']:<7}{us:.2f}")
    print("       өргөтгөлийн дараалал:", " -> ".join(r["order"]))
