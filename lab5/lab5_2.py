from collections import deque

graph = {
    "S":  [("A", 20), ("B", 5)],
    "A":  [("A", 100), ("G1", 30), ("G2", 26)],
    "B":  [("A", 14), ("B", 100)],
    "G1": [],
    "G2": [],
}
goals = {"G1", "G2"}

def bfs(graph, start, goals, remember_visited=True):
    queue = deque([(start, [start], 0)])
    visited = set()
    order = []
    while queue:
        node, path, cost = queue.popleft()
        if remember_visited:
            if node in visited:
                continue
            visited.add(node)
        order.append(node)
        if node in goals:
            return order, path, cost
        for nb, w in graph.get(node, []):
            queue.append((nb, path + [nb], cost + w))
    return order, None, None

for label, flag in [("Модны хайлт (очсон зангилаа санахгүй)", False),
                    ("Графын хайлт (очсон зангилааг санана)", True)]:
    order, path, cost = bfs(graph, "S", goals, flag)
    print(label)
    print("  Өргөтгөх дараалал:", " -> ".join(order))
    print("  Зам:", " -> ".join(path) if path else "Аль нь ч биш")
    print("  Замын өртөг:", cost)
