import heapq

graph = {
    "S":  [("A", 4), ("B", 10)],
    "A":  [("B", 3)],
    "B":  [("D", 6), ("C", 10)],
    "D":  [("D", 10)],
    "C":  [("G1", 6), ("G2", 5)],
    "G1": [],
    "G2": [],
}
goals = {"G1", "G2"}

def ucs(graph, start, goals):
    pq = [(0, start, [start])]
    visited = set()
    order = []
    while pq:
        cost, node, path = heapq.heappop(pq)
        if node in visited:
            continue
        visited.add(node)
        order.append(node)
        if node in goals:
            return order, path, cost
        for nb, w in graph.get(node, []):
            if nb not in visited:
                heapq.heappush(pq, (cost + w, nb, path + [nb]))
    return order, None, float("inf")

order, path, cost = ucs(graph, "S", goals)
print("Өргөтгөлийн дараалал:", " -> ".join(order))
print("Зам:", " -> ".join(path) if path else "None")
print("Өртөг:", cost)
