def last_row(a, b, a_start=0, a_stop=None, b_start=0, b_stop=None, reverse=False):
    a_stop = len(a) if a_stop is None else a_stop
    b_stop = len(b) if b_stop is None else b_stop
    width = b_stop - b_start
    previous = [0] * (width + 1)
    current = [0] * (width + 1)
    if reverse:
        a_indices = range(a_stop - 1, a_start - 1, -1)
        b_indices = range(b_stop - 1, b_start - 1, -1)
    else:
        a_indices = range(a_start, a_stop)
        b_indices = range(b_start, b_stop)
    for i in a_indices:
        current[0] = 0
        for j, k in enumerate(b_indices, 1):
            if a[i] == b[k]:
                current[j] = previous[j - 1] + 1
            else:
                current[j] = max(previous[j], current[j - 1])
        previous, current = current, previous
    return previous


def lcs(a, b):
    n, m = len(a), len(b)
    table = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if a[i - 1] == b[j - 1]:
                table[i][j] = table[i - 1][j - 1] + 1
            else:
                table[i][j] = max(table[i - 1][j], table[i][j - 1])
    pairs = []
    i, j = n, m
    while i and j:
        if a[i - 1] == b[j - 1]:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif table[i - 1][j] >= table[i][j - 1]:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    text = "".join(a[i] for i, _ in pairs)
    return text, pairs, n * m, table


def hirschberg(a, b):
    swapped = len(a) < len(b)
    x, y = (b, a) if swapped else (a, b)
    if not x or not y:
        return "", [], 0, None
    pending = [(0, len(x), 0, len(y))]
    pairs = []
    cells = 0
    while pending:
        x_start, x_stop, y_start, y_stop = pending.pop()
        height, width = x_stop - x_start, y_stop - y_start
        if height == 1:
            for j in range(y_start, y_stop):
                if x[x_start] == y[j]:
                    pairs.append((j, x_start) if swapped else (x_start, j))
                    break
            continue
        if width == 1:
            for i in range(x_start, x_stop):
                if x[i] == y[y_start]:
                    pairs.append((y_start, i) if swapped else (i, y_start))
                    break
            continue
        middle = (x_start + x_stop) // 2
        forward = last_row(x, y, x_start, middle, y_start, y_stop)
        backward = last_row(x, y, middle, x_stop, y_start, y_stop, reverse=True)
        cells += height * width
        split = y_start + max(
            range(width + 1), key=lambda j: forward[j] + backward[width - j]
        )
        del forward, backward
        if split < y_stop:
            pending.append((middle, x_stop, split, y_stop))
        if y_start < split:
            pending.append((x_start, middle, y_start, split))
    text = "".join(a[i] for i, _ in pairs)
    return text, pairs, cells, None
