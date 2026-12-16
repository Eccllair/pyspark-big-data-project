# Описание
Приложение позволяет быстро загрузить метеорологические данные из открытых источников в hive и сохранить в hdfs.  
После чего на полученные данные обрабатываются и подготавливаются к обучению.  
На обработанных данных запускается обучение модкли.
После чего можно обращаться к модели и прогнозировать значения полей summary, daily_summary и fog.

# Запуск
## Первичная настройка
1) Установите зависимости:
```shell
poetry sync
```

2) Создайте `.env` файл и настройте его на примере с `.env.example`

## Использование
1) Загрузка данных:
    ```shell
    python src/load_data.py
    ```

2) Первичная подготовка данных, анализ и создание таблиц с данными для обучения модели:
    ```shell
    python src/load_data.py
    ```

<!-- 3) Обучкение модели:
    ```shell
    python src/nn_learning.py
    ```

## Получение предсказаний от моделей
- Классификация одной записи summary_data:
    ```shell
    python src/predict_summary.py
    ```

- Классификация погоды за день:
    ```shell
    python src/predict_daily_summary.py
    ```

- Определение вероятности тумана:
    ```shell
    python src/predict_summary_fog.py
    ``` -->

# Источники

[prasad22/weather-data](https://www.kaggle.com/datasets/prasad22/weather-data)  
[muthuj7/weather-dataset](https://www.kaggle.com/datasets/muthuj7/weather-dataset)  
[global-daily-climate-data/data](https://www.kaggle.com/datasets/guillemservera/global-daily-climate-data/data)