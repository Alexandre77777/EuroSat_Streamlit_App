import hashlib
from pathlib import Path

import streamlit as st

from classifier import EuroSATClassifier


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_eurosat_model.h5"

CLASS_LABELS = {
    0: "Однолетние культуры",
    1: "Лес",
    2: "Травянистая растительность",
    3: "Дороги",
    4: "Промышленные зоны",
    5: "Пастбища",
    6: "Многолетние культуры",
    7: "Жилые районы",
    8: "Реки",
    9: "Водоемы",
}


st.set_page_config(
    page_title="EuroSAT классификация",
    layout="wide",
)


@st.cache_resource
def get_classifier() -> EuroSATClassifier:
    return EuroSATClassifier(str(MODEL_PATH), patch_size=64, batch_size=64)


def reset_result_state() -> None:
    st.session_state.result_signature = None
    st.session_state.results = None


def get_channel_preset(channels_count: int) -> tuple[int, int, int]:
    if channels_count >= 4:
        return 4, 3, 2
    return 1, 2, 3


def render_legend(classifier: EuroSATClassifier) -> None:
    st.sidebar.header("Легенда")
    for class_id, color in classifier.class_colors.items():
        label = CLASS_LABELS.get(class_id, classifier.class_names[class_id])
        color_css = f"rgb({color[0]}, {color[1]}, {color[2]})"
        st.sidebar.markdown(
            f"""
            <div class="legend-row">
                <span class="legend-color" style="background:{color_css};"></span>
                <span>{label}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_statistics(results: dict) -> None:
    statistics = results.get("statistics", [])
    if not statistics:
        return

    st.subheader("Доля классов")
    table_rows = [
        {
            "Класс": CLASS_LABELS.get(row["class_id"], row["class_name"]),
            "Пиксели": row["pixels"],
            "Доля": f"{row['percent']:.2f}%",
        }
        for row in statistics
    ]
    st.dataframe(table_rows, use_container_width=True, hide_index=True)


st.markdown(
    """
    <style>
        .block-container { padding-top: 2rem; }
        .stButton > button { width: 100%; }
        .legend-row {
            align-items: center;
            display: flex;
            font-size: 0.92rem;
            gap: 0.55rem;
            margin: 0.45rem 0;
        }
        .legend-color {
            border: 1px solid rgba(49, 51, 63, 0.16);
            border-radius: 3px;
            display: inline-block;
            flex: 0 0 1rem;
            height: 1rem;
            width: 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("EuroSAT классификация спутниковых снимков")

if not MODEL_PATH.exists():
    st.error(f"Файл модели не найден: {MODEL_PATH}")
    st.stop()

classifier = get_classifier()
render_legend(classifier)

if "active_file_signature" not in st.session_state:
    st.session_state.active_file_signature = None
if "preview_signature" not in st.session_state:
    st.session_state.preview_signature = None
if "preview_bytes" not in st.session_state:
    st.session_state.preview_bytes = None
if "result_signature" not in st.session_state:
    st.session_state.result_signature = None
if "results" not in st.session_state:
    st.session_state.results = None

uploaded_file = st.file_uploader(
    "Растровое изображение",
    type=["tif", "tiff", "jpg", "jpeg", "png"],
)

if uploaded_file is None:
    st.stop()

file_bytes = uploaded_file.getvalue()
file_hash = hashlib.sha256(file_bytes).hexdigest()
file_size = len(file_bytes)
file_signature = f"{uploaded_file.name}:{file_size}:{file_hash}"

if st.session_state.active_file_signature != file_signature:
    st.session_state.active_file_signature = file_signature
    st.session_state.preview_signature = None
    st.session_state.preview_bytes = None
    reset_result_state()

channels_count = classifier.check_channels(file_bytes)
channels_value = None

if channels_count > 3:
    st.info(f"В изображении найдено каналов: {channels_count}")
    available_presets = ["4,3,2", "1,2,3", "Свои"]
    if channels_count >= 8:
        available_presets.insert(1, "8,4,3")

    preset = st.selectbox("RGB-композит", available_presets)

    if preset == "Свои":
        default_r, default_g, default_b = get_channel_preset(channels_count)
        channel_columns = st.columns(3)
        with channel_columns[0]:
            red = st.number_input("R", 1, channels_count, default_r)
        with channel_columns[1]:
            green = st.number_input("G", 1, channels_count, default_g)
        with channel_columns[2]:
            blue = st.number_input("B", 1, channels_count, default_b)
        channels_value = f"{red},{green},{blue}"
    else:
        channels_value = preset

input_signature = f"{file_signature}:{channels_value or 'rgb'}"

if st.session_state.result_signature != input_signature:
    st.session_state.results = None
    st.session_state.result_signature = None

if st.session_state.preview_signature != input_signature:
    with st.spinner("Создание превью..."):
        st.session_state.preview_bytes = classifier.create_preview(file_bytes, channels_value)
        st.session_state.preview_signature = input_signature

preview_column, result_column = st.columns(2)

with preview_column:
    st.subheader("Изображение")
    st.image(st.session_state.preview_bytes, use_container_width=True)
    st.caption(f"Размер файла: {file_size / 1024 / 1024:.2f} МБ")

with result_column:
    st.subheader("Карта классов")
    if st.session_state.results:
        st.image(st.session_state.results["visualization"], use_container_width=True)

if st.button("Классифицировать", type="primary", use_container_width=True):
    with st.spinner("Загрузка модели и классификация..."):
        try:
            classifier.load_model()
            st.session_state.results = classifier.classify_all(file_bytes, channels_value)
            st.session_state.result_signature = input_signature
            st.rerun()
        except Exception as exc:
            st.error(f"Ошибка классификации: {exc}")

if not st.session_state.results:
    st.stop()

st.divider()
render_statistics(st.session_state.results)

base_name = Path(uploaded_file.name).stem
download_columns = st.columns(3)

with download_columns[0]:
    st.download_button(
        "PNG",
        data=st.session_state.results["visualization"],
        file_name=f"{base_name}_classes.png",
        mime="image/png",
        use_container_width=True,
    )

with download_columns[1]:
    st.download_button(
        "GeoTIFF",
        data=st.session_state.results["geotiff"],
        file_name=f"{base_name}_classes.tif",
        mime="image/tiff",
        use_container_width=True,
    )

with download_columns[2]:
    st.download_button(
        "GeoJSON",
        data=st.session_state.results["geojson"],
        file_name=f"{base_name}_classes.geojson",
        mime="application/geo+json",
        use_container_width=True,
    )
