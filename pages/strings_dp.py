import plotly.express as px
import streamlit as st

from algorithms import hirschberg, last_row, lcs
from experiments import run_experiment


MATCH_ENERGY = -1
SKIP_ENERGY = 1


def path_energy(length_a, length_b, match_count):
    skip_count = length_a + length_b - 2 * match_count
    return skip_count * SKIP_ENERGY + match_count * MATCH_ENERGY


def energy_table(length_table):
    energies = []
    for i, row in enumerate(length_table):
        energy_row = []
        for j, match_count in enumerate(row):
            energy_row.append(path_energy(i, j, match_count))
        energies.append(energy_row)
    return energies


st.set_page_config(page_title="Строки и ДП", layout="wide")
st.sidebar.page_link("app.py", label="Главная")
st.sidebar.page_link("pages/sorts.py", label="ИДЗ 1 · Сортировки")
st.sidebar.page_link("pages/strings_dp.py", label="ИДЗ 2 · Строки и ДП")
st.title(":violet[Строки и динамическое программирование]")

with st.form("inputs"):
    left, right = st.columns(2)
    input_a = left.text_input("Строка A", "ACGTGA", max_chars=500)
    input_b = right.text_input("Строка B", "AGTA", max_chars=500)
    calculate = st.form_submit_button("Сравнить", type="primary")
if calculate or "solution" not in st.session_state:
    st.session_state.solution = (input_a, input_b, lcs(input_a, input_b), hirschberg(input_a, input_b))
string_a, string_b, lcs_result, hirschberg_result = st.session_state.solution
st.caption(f"Последний расчёт: N = {len(string_a)}, M = {len(string_b)}. Регистр и пробелы учитываются.")

view = st.radio("Представление схем", ["Длина LCS", "Энергия пути"], horizontal=True)
show_energy = view == "Энергия пути"
value_label = "Энергия" if show_energy else "Длина LCS"
if show_energy:
    st.info("Пропуск: +1, совпадение: −1. Энергия — сумма стоимостей шагов в условных единицах.")
    st.latex(r"E=(N+M-2L)-L=N+M-3L")
    st.metric("Минимальная энергия полного пути", path_energy(len(string_a), len(string_b), len(lcs_result[0])))

result_tab, table_tab, split_tab, experiment_tab = st.tabs(
    ["Результат", "Таблица LCS", "Хиршберг", "Эксперимент"]
)
with result_tab:
    left, right = st.columns(2)
    for column, name, result, memory in (
        (left, "LCS", lcs_result, "O(NM)"),
        (right, "Хиршберг", hirschberg_result, "O(min(N, M))"),
    ):
        with column:
            subsequence, positions, cell_count, _ = result
            st.subheader(name)
            st.code(subsequence or "∅", language=None)
            st.write(f"Длина: **{len(subsequence)}** · Ячейки ДП: **{cell_count}**")
            st.caption(f"Время O(NM), дополнительная память {memory}.")
    st.caption("Односимвольные поиски Хиршберга не входят в счётчик ячеек ДП.")
    if lcs_result[0] != hirschberg_result[0]:
        st.info("Оптимальных ответов несколько: подпоследовательности могут различаться при одинаковой длине.")

demo_a, demo_b = string_a[:18], string_b[:18]
length_table = lcs(demo_a, demo_b)[3]
with table_tab:
    st.caption(f"Схема для первых 18 символов: A = {demo_a!r}, B = {demo_b!r}. i и j — длины префиксов.")
    matrix = energy_table(length_table) if show_energy else length_table
    chart = px.imshow(
        matrix, text_auto=True, aspect="auto",
        color_continuous_scale="RdBu" if show_energy else "Blues",
        labels={"x": "j", "y": "i", "color": value_label},
    )
    st.plotly_chart(chart, width="stretch")

with split_tab:
    long_string, short_string = demo_a, demo_b
    if len(long_string) < len(short_string):
        long_string, short_string = short_string, long_string
    st.caption("Первое деление задачи на первых 18 символах. Длинная строка делится пополам.")
    if min(len(long_string), len(short_string)) <= 1:
        st.write("Базовый случай: пустая строка или поиск одного символа. Деление не требуется.")
    else:
        middle = len(long_string) // 2
        left_profile = last_row(long_string, short_string, 0, middle)
        right_profile = last_row(long_string, short_string, middle, reverse=True)[::-1]
        if show_energy:
            left_profile = [path_energy(middle, j, count) for j, count in enumerate(left_profile)]
            right_profile = [path_energy(len(long_string) - middle, len(short_string) - j, count)
                             for j, count in enumerate(right_profile)]
        totals = [left + right for left, right in zip(left_profile, right_profile)]
        if show_energy:
            split = min(range(len(totals)), key=lambda j: totals[j])
        else:
            split = max(range(len(totals)), key=lambda j: totals[j])
        st.text(f"Длинная: {long_string[:middle]} | {long_string[middle:]}\n"
                f"Короткая: {short_string[:split] or '∅'} | {short_string[split:] or '∅'}")
        chart = px.line(
            {"Левая часть": left_profile, "Правая часть": right_profile, "Сумма": totals},
            markers=True, labels={"index": "Граница в короткой строке", "value": value_label},
        )
        chart.add_vline(x=split, line_dash="dot")
        st.plotly_chart(chart, width="stretch")
        st.write(f"Граница j = **{split}**, {'минимум' if show_energy else 'максимум'} суммы: **{totals[split]}**.")

with experiment_tab:
    with st.form("experiment_form"):
        sizes = st.multiselect("Размеры A", [50, 100, 250, 500, 1000, 2000, 3000], default=[50, 100, 250])
        left, right = st.columns(2)
        data_mode = left.selectbox("Вторая строка", ["Независимая строка", "Копия A с изменениями"])
        alphabet = right.text_input("Алфавит эксперимента", "ACGT", max_chars=30)
        mutation_rate = left.slider("Вероятность изменения для копии", 0.0, 0.5, 0.1, 0.05)
        random_seed = right.number_input("Первый номер набора", 0, 100000, 42)
        measure = st.form_submit_button("Измерить время и память", type="primary")
    st.caption("Для каждого размера создаются пять пар. Оба алгоритма получают одинаковые строки. "
               "Время и память измеряются отдельными запусками.")
    if measure:
        if not sizes:
            st.error("Выбери хотя бы один размер.")
        else:
            try:
                data_kind = "random" if data_mode == "Независимая строка" else "mutated"
                with st.spinner("Измеряем время и память..."):
                    rows, samples = run_experiment(sorted(sizes), data_kind, random_seed, alphabet, mutation_rate)
                st.session_state.experiment = (rows, samples, data_mode, alphabet, mutation_rate, random_seed)
            except (ValueError, RuntimeError) as error:
                st.error(str(error))
    if "experiment" in st.session_state:
        rows, samples, used_mode, used_alphabet, used_rate, used_seed = st.session_state.experiment
        st.caption(f"Последний опыт: {used_mode}; алфавит {used_alphabet!r}; наборы {used_seed}–{used_seed + 4}."
                   + (f" Вероятность изменения: {used_rate:.0%}." if used_mode != "Независимая строка" else ""))
        metrics = {"Время, мс": "time_ms", "Память, КиБ": "memory_kb", "Ячейки ДП": "cells"}
        metric_name = st.radio("Что сравнить", list(metrics), horizontal=True)
        metric_field = metrics[metric_name]
        chart = px.line(
            rows, x="n", y=metric_field, color="algorithm", markers=True,
            error_y="std_ms" if metric_field == "time_ms" else None,
            labels={"n": "Длина A", metric_field: metric_name, "algorithm": "Алгоритм"},
        )
        st.plotly_chart(chart, width="stretch")
        st.caption("Среднее по пяти наборам. Отрезки — стандартное отклонение времени. "
                   "Память — отслеживаемые выделения Python, а не вся RAM процесса.")
        st.table([{
            "Алгоритм": row["algorithm"], "N": row["n"], "Среднее M": round(row["m"], 1),
            "Время, мс": round(row["time_ms"], 3), "Разброс, мс": round(row["std_ms"], 3),
            "Память, КиБ": round(row["memory_kb"], 2), "Ячейки ДП": round(row["cells"]),
        } for row in rows])
        with st.expander("Посмотреть использованные строки"):
            sample_index = st.selectbox("Пара", range(len(samples)),
                                        format_func=lambda i: f"N={samples[i]['n']}, набор {samples[i]['seed']}")
            sample = samples[sample_index]
            st.text(f"A ({len(sample['a'])}): {sample['a']}\nB ({len(sample['b'])}): {sample['b']}")
