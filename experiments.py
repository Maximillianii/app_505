import random
import statistics
import time
import tracemalloc
from threading import Lock

from algorithms import hirschberg, lcs


_lock = Lock()


def generate_pair(n, kind, seed, alphabet="ACGT", mutation_rate=0.1):
    alphabet = "".join(dict.fromkeys(alphabet))
    if n < 1 or not alphabet:
        raise ValueError("Длина должна быть положительной, алфавит — непустым.")
    if kind not in ("random", "mutated"):
        raise ValueError("Тип данных: random или mutated.")
    if kind == "mutated" and (len(alphabet) < 2 or not 0 <= mutation_rate <= 1):
        raise ValueError("Для мутаций нужны минимум два символа и вероятность от 0 до 1.")
    rng = random.Random(seed)
    a = "".join(rng.choices(alphabet, k=n))
    if kind == "random":
        return a, "".join(rng.choices(alphabet, k=n))
    b = []
    for char in a:
        if rng.random() >= mutation_rate:
            b.append(char)
        else:
            event = rng.randrange(3)
            if event == 0:
                b.append(rng.choice(alphabet.replace(char, "")))
            elif event == 1:
                b.extend((rng.choice(alphabet), char))
    return a, "".join(b)


def run_experiment(sizes, kind="random", seed=42, alphabet="ACGT", mutation_rate=0.1, progress=None):
    sizes = list(sizes)
    algorithms = [("LCS", lcs), ("Хиршберг", hirschberg)]
    rows, examples = [], []
    done, total = 0, len(sizes) * 10
    with _lock:
        if tracemalloc.is_tracing():
            raise RuntimeError("Перед экспериментом остановите другой профайлер tracemalloc.")
        if progress:
            progress(done, total)
        for n in sizes:
            measurements = {name: [] for name, _ in algorithms}
            for repeat in range(5):
                a, b = generate_pair(n, kind, seed + repeat, alphabet, mutation_rate)
                examples.append({"n": n, "repeat": repeat + 1, "seed": seed + repeat, "a": a, "b": b})
                order = algorithms if repeat % 2 == 0 else algorithms[::-1]
                for name, algorithm in order:
                    start = time.perf_counter()
                    result = algorithm(a, b)
                    elapsed = (time.perf_counter() - start) * 1000
                    cells = result[2]
                    del result
                    if tracemalloc.is_tracing():
                        raise RuntimeError("Другой профайлер включил tracemalloc во время эксперимента.")
                    tracemalloc.start()
                    try:
                        result = algorithm(a, b)
                        peak = tracemalloc.get_traced_memory()[1]
                    finally:
                        tracemalloc.stop()
                    del result
                    measurements[name].append((elapsed, peak / 1024, cells, len(b)))
                    done += 1
                    if progress:
                        progress(done, total)
            for name, _ in algorithms:
                values = measurements[name]
                times = [value[0] for value in values]
                rows.append({
                    "algorithm": name,
                    "n": n,
                    "m": statistics.mean(value[3] for value in values),
                    "time_ms": statistics.mean(times),
                    "std_ms": statistics.stdev(times),
                    "memory_kb": statistics.mean(value[1] for value in values),
                    "cells": statistics.mean(value[2] for value in values),
                })
    return rows, examples
