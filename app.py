import streamlit as st

st.set_page_config(page_title="Алгоритмы и структуры данных", layout="wide")
st.sidebar.page_link("app.py", label="Главная")
st.sidebar.page_link("pages/sorts.py", label="ИДЗ 1 · Сортировки")
st.sidebar.page_link("pages/strings_dp.py", label="ИДЗ 2 · Строки и ДП")

st.caption("МАКСИМ КОПЫЛОВ · ГРУППА Б06-505")
st.title("Алгоритмы и структуры данных")
left, right = st.columns(2)
with left, st.container(border=True):
    st.subheader(":blue[01 · Сортировки]")
    st.write("Глупая сортировка, пузырёк, QuickSort и Bitonic GPU.")
    st.page_link("pages/sorts.py", label="Открыть Sorting Lab")
with right, st.container(border=True):
    st.subheader(":violet[02 · Строки и динамическое программирование]")
    st.write("LCS и Хиршберг")
    st.page_link("pages/strings_dp.py", label="Открыть Dynamic Lab")
