import heapq
from collections import deque
from itertools import count


def _result(order, path, cost):
    return {"order": order, "path": path, "cost": cost, "expanded": len(order)}


def bfs(graph, start, goals):
    queue = deque([(start, [start], 0)])
    visited, order = set(), []
    while queue:
        node, path, cost = queue.popleft()
        if node in visited:
            continue
        visited.add(node)
        order.append(node)
        if node in goals:
            return _result(order, path, cost)
        for nb, w in graph.get(node, []):
            queue.append((nb, path + [nb], cost + w))
    return _result(order, None, float("inf"))


def ucs(graph, start, goals):
    tie = count()
    pq = [(0, next(tie), start, [start])]
    visited, order = set(), []
    while pq:
        cost, _, node, path = heapq.heappop(pq)
        if node in visited:
            continue
        visited.add(node)
        order.append(node)
        if node in goals:
            return _result(order, path, cost)
        for nb, w in graph.get(node, []):
            heapq.heappush(pq, (cost + w, next(tie), nb, path + [nb]))
    return _result(order, None, float("inf"))


def gbfs(graph, start, goals, h):
    tie = count()
    pq = [(h[start], next(tie), start, [start], 0)]
    visited, order = set(), []
    while pq:
        _, _, node, path, cost = heapq.heappop(pq)
        if node in visited:
            continue
        visited.add(node)
        order.append(node)
        if node in goals:
            return _result(order, path, cost)
        for nb, w in graph.get(node, []):
            heapq.heappush(pq, (h[nb], next(tie), nb, path + [nb], cost + w))
    return _result(order, None, float("inf"))


def a_star(graph, start, goals, h):
    tie = count()
    pq = [(h[start], next(tie), start, [start], 0)]
    visited, order = set(), []
    while pq:
        _, _, node, path, cost = heapq.heappop(pq)
        if node in visited:
            continue
        visited.add(node)
        order.append(node)
        if node in goals:
            return _result(order, path, cost)
        for nb, w in graph.get(node, []):
            heapq.heappush(pq, (cost + w + h[nb], next(tie), nb, path + [nb], cost + w))
    return _result(order, None, float("inf"))
