# EuroSAT Satellite Image Classifier

Веб-приложение на Streamlit для классификации спутниковых снимков по 10 классам земного покрова. Модель TensorFlow загружается локально из папки `models`, а обработка изображения выполняется внутри приложения.

## Возможности

- загрузка `GeoTIFF`, `TIFF`, `JPG`, `JPEG` и `PNG`;
- выбор RGB-каналов для мультиспектральных снимков;
- классификация изображения патчами 64 x 64 пикселя;
- просмотр цветной карты классов;
- статистика долей классов;
- скачивание результата в `PNG`, `GeoTIFF` и `GeoJSON`.

## Классы

| Класс | Название |
| --- | --- |
| `AnnualCrop` | Однолетние культуры |
| `Forest` | Лес |
| `HerbaceousVegetation` | Травянистая растительность |
| `Highway` | Дороги |
| `Industrial` | Промышленные зоны |
| `Pasture` | Пастбища |
| `PermanentCrop` | Многолетние культуры |
| `Residential` | Жилые районы |
| `River` | Реки |
| `SeaLake` | Водоемы |

## Структура проекта

```text
.
├── app.py
├── classifier.py
├── requirements.txt
├── .streamlit/
│   └── config.toml
└── models/
    └── best_eurosat_model.h5
```

## Установка

Требуется Python 3.10 или новее.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Файл модели должен находиться здесь:

```text
models/best_eurosat_model.h5
```

## Запуск

```bash
streamlit run app.py
```

После запуска приложение будет доступно по адресу:

```text
http://localhost:8501
```

## Деплой на Streamlit Community Cloud

При создании приложения укажите:

- Repository: `Alexandre77777/EuroSat_Streamlit_App`;
- Branch: `main`;
- Main file path: `app.py`;
- Python version: `3.10`.

Зависимости устанавливаются из `requirements.txt`. Конфигурация Streamlit находится в `.streamlit/config.toml`.

## Использование

1. Загрузите растровое изображение.
2. Для мультиспектрального изображения выберите RGB-композит.
3. Нажмите `Классифицировать`.
4. Скачайте нужный формат результата.

## Параметры обработки

Основные параметры задаются при создании классификатора в `app.py`:

```python
EuroSATClassifier(str(MODEL_PATH), patch_size=64, batch_size=64)
```

`patch_size` определяет размер фрагмента изображения для предсказания, а `batch_size` задает количество фрагментов, которые модель обрабатывает за один проход.
