import heapq


def a_star_search(graph, start, goal, heuristic):
    priority_queue = []
    heapq.heappush(priority_queue, (0 + heuristic[start], 0, start, []))
    visited = set()

    while priority_queue:
        _, cost, node, path = heapq.heappop(priority_queue)
        if node in visited:
            continue
        visited.add(node)
        path = path + [node]
        if node == goal:
            return path, cost
        for neighbor, weight in graph.get(node, []):
            heapq.heappush(priority_queue,
                           (cost + weight + heuristic[neighbor], cost + weight, neighbor, path))
    return None, float("inf")


graph = {
    "A": [("B", 1), ("C", 4)],
    "B": [("D", 2)],
    "C": [("E", 1)],
    "D": [("E", 3)],
    "E": [],
}

heuristic = {"A": 4, "B": 2, "C": 1, "D": 1, "E": 0}

print("A* Search Path:", a_star_search(graph, "A", "E", heuristic))
