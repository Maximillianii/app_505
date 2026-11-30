import plotly.graph_objects as go
import streamlit as st

from algorithms import hirschberg, last_row, lcs
from experiments import generate_pair, run_experiment


st.set_page_config(page_title="Строки и ДП", layout="wide")
st.sidebar.page_link("app.py", label="Главная")
st.sidebar.page_link("pages/sorts.py", label="ИДЗ 1 · Сортировки")
st.sidebar.page_link("pages/strings_dp.py", label="ИДЗ 2 · Строки и ДП")
st.title(":violet[Строки и динамическое программирование]")
st.caption("LCS и Хиршберг находят общую подпоследовательность: порядок символов сохраняется, пропуски разрешены.")

source = st.radio("Откуда взять строки", ["Ввести самостоятельно", "Создать случайные"], horizontal=True)
with st.form("inputs"):
    if source == "Ввести самостоятельно":
        left, right = st.columns(2)
        input_a = left.text_input("Строка A", "ACGTGA", max_chars=500)
        input_b = right.text_input("Строка B", "AGTA", max_chars=500)
        st.caption("Регистр и пробелы учитываются.")
    else:
        left, right = st.columns(2)
        length = left.number_input("Длина A", 1, 500, 30)
        alphabet = right.text_input("Из каких символов", "ACGT", max_chars=30)
        kind = left.selectbox("Как создать B", ["Независимая строка", "Копия A с изменениями"])
        rate = right.slider("Вероятность изменения символа", 0.0, 0.5, 0.1, 0.05)
        seed = st.number_input("Номер набора", 0, 100000, 42)
        st.caption("Одинаковые настройки и номер дают те же строки. Изменение — равновероятная замена, вставка или удаление.")
    submitted = st.form_submit_button("Сравнить", type="primary")

if "solution" not in st.session_state:
    st.session_state.solution = ("ACGTGA", "AGTA", lcs("ACGTGA", "AGTA"), hirschberg("ACGTGA", "AGTA"))
if submitted:
    try:
        if source == "Создать случайные":
            input_a, input_b = generate_pair(length, "random" if kind == "Независимая строка" else "mutated",
                                            seed, alphabet, rate)
        st.session_state.solution = (input_a, input_b, lcs(input_a, input_b), hirschberg(input_a, input_b))
    except ValueError as error:
        st.error(str(error))

a, b, table_result, linear_result = st.session_state.solution
st.caption(f"Последний расчёт: N = {len(a)}, M = {len(b)}.")
view = st.radio("Представление схем", ["Длина LCS", "Энергия пути"], horizontal=True)
energy = view == "Энергия пути"
if energy:
    st.info("Совпадение даёт −1 к энергии, пропуск +1. ДП ищет путь с минимальной суммой. "
            "Это модель основного состояния в условных единицах; оптимальная подпоследовательность сохраняется.")
    st.latex(r"E_{ij}=i+j-3D_{ij},\qquad E_{\min}=N+M-3L")

result_tab, table_tab, split_tab, experiment_tab = st.tabs(
    ["Результат", "Таблица LCS", "Хиршберг", "Эксперимент"]
)

with result_tab:
    left, right = st.columns(2)
    for column, name, result, memory in (
        (left, "LCS", table_result, "O(NM)"),
        (right, "Хиршберг", linear_result, "O(min(N, M))"),
    ):
        with column, st.container(border=True):
            st.subheader(f":{'blue' if name == 'LCS' else 'violet'}[{name}]")
            st.code(result[0] or "∅", language=None)
            st.write(f"Длина: **{len(result[0])}** · Ячейки ДП: **{result[2]}**")
            st.caption(f"Время O(NM), дополнительная память {memory}.")
    st.caption("Счётчик учитывает заполненные ячейки ДП. Односимвольные поиски Хиршберга в него не входят.")
    if table_result[0] != linear_result[0]:
        st.info("Оптимальных ответов несколько: строки ответов могут различаться при одинаковой длине.")
    with st.expander("Исходные строки и найденные позиции"):
        st.text(f"A: {a}\nB: {b}")
        st.table([{"Позиция в A": i + 1, "Позиция в B": j + 1, "Символ": a[i]}
                  for i, j in linear_result[1]])

demo_a, demo_b = a, b
if max(len(a), len(b)) > 18:
    demo_a, demo_b = a[:18], b[:18]
demo = lcs(demo_a, demo_b)[3]

with table_tab:
    if (demo_a, demo_b) != (a, b):
        st.caption("Схема рассчитана отдельно для первых 18 символов каждой строки.")
    n, m = len(demo_a), len(demo_b)
    step = st.slider("Вычислено ячеек", 0, n * m, n * m) if n * m else 0
    values = [[(i + j - 3 * demo[i][j] if energy else demo[i][j])
               if i == 0 or j == 0 or (i - 1) * m + j <= step else None
               for j in range(m + 1)] for i in range(n + 1)]
    fig = go.Figure(go.Heatmap(
        z=values, text=[[str(v) if v is not None else "" for v in row] for row in values],
        texttemplate="%{text}", colorscale="RdBu" if energy else "Blues",
        colorbar=dict(title="Энергия" if energy else "Длина"),
        xgap=2, ygap=2, hovertemplate="i=%{y}, j=%{x}<br>Значение: %{z}<extra></extra>"
    ))
    if step and m:
        i, j = divmod(step - 1, m)
        fig.add_shape(type="rect", x0=j+.55, x1=j+1.45, y0=i+.55, y1=i+1.45,
                      line=dict(color="#f59e0b", width=3))
    if step == n * m:
        i, j = n, m
        path = [(j, i)]
        while i or j:
            if i and j and demo_a[i - 1] == demo_b[j - 1]:
                i, j = i - 1, j - 1
            elif i and (not j or demo[i - 1][j] >= demo[i][j - 1]):
                i -= 1
            else:
                j -= 1
            path.append((j, i))
        fig.add_trace(go.Scatter(x=[p[0] for p in path], y=[p[1] for p in path],
                                mode="lines+markers", line=dict(color="#7c3aed", width=3),
                                name="Обратный ход"))
    fig.update_xaxes(tickvals=list(range(m + 1)), ticktext=["∅"] + list(demo_b), side="top", title="B")
    fig.update_yaxes(tickvals=list(range(n + 1)), ticktext=["∅"] + list(demo_a), autorange="reversed", title="A")
    fig.update_layout(template="plotly_white", height=max(330, 130 + 24 * n), margin=dict(t=40, b=30))
    st.plotly_chart(fig, width="stretch")
    if energy:
        st.latex(r"E_{ij}=\min\left(E_{i-1,j}+1,\ E_{i,j-1}+1,\ E_{i-1,j-1}-1\ \text{при совпадении}\right)")
        st.caption("Границы: E[i, 0] = i, E[0, j] = j. Диагональ разрешена только при одинаковых символах.")
    else:
        st.latex(r"D_{ij}=\begin{cases}D_{i-1,j-1}+1,&A_{i-1}=B_{j-1}\\\max(D_{i-1,j},D_{i,j-1}),&A_{i-1}\ne B_{j-1}\end{cases}")
        st.caption("Нулевые строка и столбец равны 0. D[i, j] — длина LCS первых i и j символов.")
    st.caption("Линия показывает восстановление ответа после заполнения всей таблицы.")

with split_tab:
    if (demo_a, demo_b) != (a, b):
        st.caption("Разбор первых 18 символов каждой строки.")
    swapped = len(demo_a) < len(demo_b)
    x, y = (demo_b, demo_a) if swapped else (demo_a, demo_b)
    if min(len(x), len(y)) <= 1:
        st.write("Базовый случай: пустая строка или поиск одного символа. Делить задачу не нужно.")
    else:
        middle = len(x) // 2
        forward = last_row(x, y, 0, middle)
        backward = last_row(x, y, middle, reverse=True)[::-1]
        split = max(range(len(y) + 1), key=lambda j: forward[j] + backward[j])
        st.write(f"X = {'B' if swapped else 'A'} — длинная строка; Y = {'A' if swapped else 'B'} — короткая.")
        st.text(f"X: {x[:middle]} | {x[middle:]}\nY: {y[:split] or '∅'} | {y[split:] or '∅'}")
        if energy:
            forward = [middle + j - 3 * value for j, value in enumerate(forward)]
            backward = [len(x) - middle + len(y) - j - 3 * value for j, value in enumerate(backward)]
        total = [f + r for f, r in zip(forward, backward)]
        fig = go.Figure()
        for name, values, color in (("Левая часть", forward, "#2563eb"),
                                     ("Правая часть", backward, "#f59e0b"),
                                     ("Сумма", total, "#7c3aed")):
            fig.add_trace(go.Scatter(x=list(range(len(y) + 1)), y=values, mode="lines+markers",
                                    name=name, line=dict(color=color)))
        fig.add_vline(x=split, line_dash="dot", line_color="#7c3aed")
        fig.update_layout(template="plotly_white", height=350, xaxis_title="Граница в Y",
                          yaxis_title="Энергия" if energy else "Длина", legend=dict(orientation="h"))
        st.plotly_chart(fig, width="stretch")
        st.write(f"Выбран j = **{split}**: {'минимум' if energy else 'максимум'} суммы — **{total[split]}**.")
        st.caption("Прямой проход считает левые части, обратный — правые. "
                   "После выбора границы тем же способом решаются две меньшие задачи. Профили родителя освобождаются.")

with experiment_tab:
    st.write("Для каждого размера создаются пять новых пар строк. Оба алгоритма получают одни и те же пары. "
             "Все использованные строки можно посмотреть под результатами.")
    with st.form("experiment_form"):
        sizes = st.multiselect("Размеры A", [50, 100, 250, 500, 1000, 2000, 3000], default=[50, 100, 250])
        left, right = st.columns(2)
        exp_kind = left.selectbox("Вторая строка", ["Независимая строка", "Копия A с изменениями"])
        exp_alphabet = right.text_input("Алфавит эксперимента", "ACGT", max_chars=30)
        exp_rate = left.slider("Вероятность изменения", 0.0, 0.5, 0.1, 0.05)
        exp_seed = right.number_input("Первый номер набора", 0, 100000, 42)
        run = st.form_submit_button("Измерить время и память", type="primary")
    st.caption("Время и пик Python-памяти измеряются отдельными запусками. "
               "Большие размеры дольше обрабатываются; для отчёта запускай приложение локально.")
    if run:
        if not sizes:
            st.error("Выбери хотя бы один размер.")
        else:
            bar = st.progress(0.0)
            try:
                rows, pairs = run_experiment(sorted(sizes), "random" if exp_kind == "Независимая строка" else "mutated",
                                             exp_seed, exp_alphabet, exp_rate,
                                             progress=lambda done, total: bar.progress(done / total))
                st.session_state.experiment = (rows, pairs, exp_kind, exp_alphabet, exp_rate, exp_seed)
            except (ValueError, RuntimeError) as error:
                st.error(str(error))
            finally:
                bar.empty()
    if "experiment" in st.session_state:
        rows, pairs, used_kind, used_alphabet, used_rate, used_seed = st.session_state.experiment
        st.caption(f"Последний опыт: {used_kind}; алфавит {used_alphabet!r}; наборы {used_seed}–{used_seed + 4}."
                   + (f" Вероятность изменения: {used_rate:.0%}." if used_kind != "Независимая строка" else ""))
        metric = st.radio("Что сравнить", ["Время, мс", "Память, КиБ", "Ячейки ДП"], horizontal=True)
        field = {"Время, мс": "time_ms", "Память, КиБ": "memory_kb", "Ячейки ДП": "cells"}[metric]
        fig = go.Figure()
        for name, color in (("LCS", "#2563eb"), ("Хиршберг", "#7c3aed")):
            group = [r for r in rows if r["algorithm"] == name]
            fig.add_trace(go.Scatter(x=[r["n"] for r in group], y=[r[field] for r in group],
                                    mode="lines+markers", name=name, line=dict(color=color),
                                    error_y=dict(type="data", array=[r["std_ms"] for r in group]) if field == "time_ms" else None))
        fig.update_layout(template="plotly_white", height=370, xaxis_title="Длина A", yaxis_title=metric)
        st.plotly_chart(fig, width="stretch")
        st.caption("Среднее по пяти наборам. Отрезки на графике времени — стандартное отклонение. "
                   "Память — отслеживаемые выделения Python, а не вся RAM процесса.")
        st.table([{"Алгоритм": r["algorithm"], "N": r["n"], "Среднее M": round(r["m"], 1),
                   "Время, мс": round(r["time_ms"], 3), "Разброс, мс": round(r["std_ms"], 3),
                   "Память, КиБ": round(r["memory_kb"], 2), "Ячейки ДП": round(r["cells"])} for r in rows])
        with st.expander("Посмотреть использованные строки"):
            index = st.selectbox("Пара", range(len(pairs)),
                                 format_func=lambda i: f"N = {pairs[i]['n']}, повтор {pairs[i]['repeat']}, набор {pairs[i]['seed']}")
            pair = pairs[index]
            st.text(f"A ({len(pair['a'])}): {pair['a']}\nB ({len(pair['b'])}): {pair['b']}")
