PLAY = True


tree = [
    [[5, 3, 6], [8, 2], [6, 7]],
    [[1, 9], [3, 3]],
    [[2, 1], [4, 3], [6, 4, 7]],
]

stats = {"leaves": 0}


def minimax_tree(node, is_max):
    if not isinstance(node, list):
        stats["leaves"] += 1
        return node
    values = [minimax_tree(child, not is_max) for child in node]
    return max(values) if is_max else min(values)


def alphabeta_tree(node, is_max, alpha=float("-inf"), beta=float("inf")):
    if not isinstance(node, list):
        stats["leaves"] += 1
        return node
    if is_max:
        v = float("-inf")
        for child in node:
            v = max(v, alphabeta_tree(child, False, alpha, beta))
            alpha = max(alpha, v)
            if alpha >= beta:
                break
        return v
    v = float("inf")
    for child in node:
        v = min(v, alphabeta_tree(child, True, alpha, beta))
        beta = min(beta, v)
        if alpha >= beta:
            break
    return v


stats["leaves"] = 0
print("Дасгал 3 мод, Minimax root =", minimax_tree(tree, True),
      "| үнэлсэн навч:", stats["leaves"])
stats["leaves"] = 0
print("Дасгал 3 мод, Alpha-Beta root =", alphabeta_tree(tree, True),
      "| үнэлсэн навч:", stats["leaves"])
print()


LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8),
         (0, 4, 8), (2, 4, 6)]
nodes = {"n": 0}


def winner(b):
    for i, j, k in LINES:
        if b[i] != " " and b[i] == b[j] == b[k]:
            return b[i]
    return None


def moves(b):
    return [i for i in range(9) if b[i] == " "]


def minimax(b, is_max):
    nodes["n"] += 1
    w = winner(b)
    if w == "X":
        return 1
    if w == "O":
        return -1
    if not moves(b):
        return 0
    best = float("-inf") if is_max else float("inf")
    for m in moves(b):
        b[m] = "X" if is_max else "O"
        val = minimax(b, not is_max)
        b[m] = " "
        best = max(best, val) if is_max else min(best, val)
    return best


def alphabeta(b, is_max, alpha=float("-inf"), beta=float("inf")):
    nodes["n"] += 1
    w = winner(b)
    if w == "X":
        return 1
    if w == "O":
        return -1
    if not moves(b):
        return 0
    if is_max:
        v = float("-inf")
        for m in moves(b):
            b[m] = "X"
            v = max(v, alphabeta(b, False, alpha, beta))
            b[m] = " "
            alpha = max(alpha, v)
            if alpha >= beta:
                break
        return v
    v = float("inf")
    for m in moves(b):
        b[m] = "O"
        v = min(v, alphabeta(b, True, alpha, beta))
        b[m] = " "
        beta = min(beta, v)
        if alpha >= beta:
            break
    return v


def best_move(b, player, search=alphabeta):
    is_max = player == "X"
    best_val = float("-inf") if is_max else float("inf")
    best_m = None
    for m in moves(b):
        b[m] = player
        val = search(b, not is_max)
        b[m] = " "
        if (is_max and val > best_val) or (not is_max and val < best_val):
            best_val, best_m = val, m
    return best_m


def show(b):
    for r in range(3):
        print(" " + " | ".join(b[3 * r:3 * r + 3]))
        if r < 2:
            print("---+---+---")


board = [" "] * 9
nodes["n"] = 0
v1 = minimax(board, True)
n1 = nodes["n"]
nodes["n"] = 0
v2 = alphabeta(board, True)
n2 = nodes["n"]
print(f"Tic-Tac-Toe хоосон самбар: Minimax утга={v1}, зангилаа={n1}")
print(f"Tic-Tac-Toe хоосон самбар: Alpha-Beta утга={v2}, зангилаа={n2}")
print("(утга 0 = хоёулаа төгс тоглоход тэнцэнэ)\n")

demo = list("XX OO    ")
print("Жишээ байрлал (X-ийн нүүдэл):")
show(demo)
m = best_move(demo, "X")
print("X-ийн хамгийн сайн нүүдэл: нүд", m, "(0-ээс эхэлж тоолно)")
demo[m] = "X"
print()
show(demo)
print("Хожсон:", winner(demo))


def play():
    b = [" "] * 9
    while True:
        show(b)
        while True:
            try:
                h = int(input("Таны нүүдэл (0-8): "))
                if h in moves(b):
                    break
            except ValueError:
                pass
            print("Буруу нүүдэл, дахин оролд.")
        b[h] = "X"
        if winner(b) or not moves(b):
            break
        b[best_move(b, "O")] = "O"
        if winner(b) or not moves(b):
            break
    show(b)
    print("Хожсон:", winner(b) or "Тэнцсэн")


if PLAY:
    play()
