"""
Анализ данных Hive таблиц:
- analytics.metrics
- analytics.cities
- analytics.countries

В результате получаются таблицы с данными для обучения модели:
- analytics.summary_data
- analytics.daily_summary_data

при перезапуске данные перезаписываются
"""

import logging

from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

logger = logging.getLogger("DataAnalysis")
logging.basicConfig(level=logging.INFO)

spark = (
    SparkSession.builder.appName("weather-data-analysis")
    .enableHiveSupport()
    .getOrCreate()
)

METRICS_TABLE = "analytics.metrics"
CITIES_TABLE = "analytics.cities"
COUNTRIES_TABLE = "analytics.countries"
SUMMARY_TABLE = "analytics.summary_data"
DAILY_SUMMARY_TABLE = "analytics.daily_summary_data"


# =====================================================================
# 1. EDA & Data Cleaning
# =====================================================================


def audit_schema(df: DataFrame) -> None:
    """Вывод схемы данных"""
    logger.info("Schema: %s", df.schema.simpleString())
    total = df.count()
    logger.info("Total rows: %d", total)
    nulls = df.select(
        *[(F.sum(F.col(c).isNull().cast("int")) / total).alias(c) for c in df.columns]
    )
    nulls.show(truncate=False)


def fix_hidden_zeros(df: DataFrame) -> DataFrame:
    """Замена данных, которые можно интерпритировать как ошибку оборудования, на NULL

    - pressure_hpa == 0   (Нулевое давление невозможно)
    - humidity_pct == 0   (Нулевая влажность невозможна)
    - visibility_km == 0  (Видимость не может быть нулевой)
    """
    for col_name in ("pressure_hpa", "humidity_pct", "visibility_km"):
        if col_name in df.columns:
            df = df.withColumn(
                col_name,
                F.when(F.col(col_name) == 0, F.lit(None)).otherwise(F.col(col_name)),
            )
    return df


def filter_physical_outliers(df: DataFrame) -> DataFrame:
    """Замена физически невозможных значений на NULL

    Допустимые значения:
    - temp_c:         [-90, 60]
    - humidity_pct:   [0, 100]
    - wind_dir_deg:   [0, 360]
    - pressure_hpa:   [870, 1085]
    - wind_speed_kmh: >= 0
    - visibility_km:  >= 0
    """
    limits = {
        "temp_c": (-90.0, 60.0),
        "humidity_pct": (0.0, 100.0),
        "wind_dir_deg": (0.0, 360.0),
        "pressure_hpa": (870.0, 1085.0),
        "wind_speed_kmh": (0.0, None),
        "visibility_km": (0.0, None),
    }
    for col_name, (lo, hi) in limits.items():
        if col_name not in df.columns:
            continue
        cond = F.lit(True)
        if lo is not None:
            cond = cond & (F.col(col_name) >= lo)
        if hi is not None:
            cond = cond & (F.col(col_name) <= hi)
        df = df.withColumn(
            col_name, F.when(cond, F.col(col_name)).otherwise(F.lit(None))
        )
    return df


def analyze_time_gaps(df: DataFrame) -> DataFrame:
    """Вычисление и пропусков в измерениях для городов.

    Returns: city_name, min_ts, max_ts, n_months, expected_months, missing_months
    """
    agg = df.groupBy("city_name").agg(
        F.min("ts").alias("min_ts"),
        F.max("ts").alias("max_ts"),
        F.countDistinct(F.date_format("ts", "yyyy-MM")).alias("n_months"),
    )
    agg = agg.withColumn(
        "expected_months",
        F.months_between(F.col("max_ts"), F.col("min_ts")).cast("int") + 1,
    )
    return agg.withColumn(
        "missing_months", F.col("expected_months") - F.col("n_months")
    )


def analyze_sparsity(df: DataFrame) -> DataFrame:
    """Расчёт числа NULL-значений столбца"""
    total = df.count()
    return df.select(
        *[(F.sum(F.col(c).isNull().cast("int")) / total).alias(c) for c in df.columns]
    )


def deduplicate(df: DataFrame) -> DataFrame:
    """Удаление дубликатов (city_name, ts), оставляется наиболее полная строка"""
    non_null = sum(
        F.col(c).isNotNull().cast("int")
        for c in df.columns
        if c not in ("city_name", "ts")
    )
    w = Window.partitionBy("city_name", "ts").orderBy(F.desc(non_null))
    return (
        df.withColumn("_rn", F.row_number().over(w))
        .filter(F.col("_rn") == 1)
        .drop("_rn")
    )


def normalize_categoricals(df: DataFrame) -> DataFrame:
    """Нормализация котегориальных строк
    удалением невидимых символов в начале и кноце строки
    и приведением строки к единому регистру

    Типы регистров:
    - precip_type: lowercase
    - summary, daily_summary: title case
    """
    if "precip_type" in df.columns:
        df = df.withColumn(
            "precip_type",
            F.when(F.col("precip_type").isNotNull(), F.lower(F.trim("precip_type"))),
        )
    for col_name in ("summary", "daily_summary"):
        if col_name in df.columns:
            df = df.withColumn(
                col_name,
                F.when(F.col(col_name).isNotNull(), F.initcap(F.trim(col_name))),
            )
    return df


def drop_constant_columns(df: DataFrame, threshold: float = 0.7) -> DataFrame:
    """Удаление сильно разряженных столбцов"""
    total = df.count()
    if total == 0:
        return df
    row = df.select(
        *[F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]
    ).collect()[0]
    null_counts = row.asDict()
    to_drop = [c for c, cnt in null_counts.items() if (cnt or 0) / total > threshold]
    if to_drop:
        logger.warning("Dropping sparse columns: %s", to_drop)
    return df.drop(*to_drop)


def clean_metrics(df: DataFrame) -> DataFrame:
    """Подготовка данных"""
    df = fix_hidden_zeros(df)
    df = filter_physical_outliers(df)
    df = normalize_categoricals(df)
    df = deduplicate(df)
    # df = drop_constant_columns(df)
    return df


# =====================================================================
# 2. Analytics
# =====================================================================


def climate_trends(metrics: DataFrame, cities: DataFrame) -> DataFrame:
    """Месячная температура и тренд осадков в стране.

    Returns: country_name, year, month, avg_temp_c, total_precip_mm, n_obs.
    """
    df = metrics.join(
        cities.select("city_name", F.col("country").alias("country_name")),
        on="city_name",
        how="left",
    )
    df = df.withColumn("year", F.year("ts")).withColumn("month", F.month("ts"))
    return df.groupBy("country_name", "year", "month").agg(
        F.avg("temp_c").alias("avg_temp_c"),
        F.sum("precipitation_mm").alias("total_precip_mm"),
        F.count("*").alias("n_obs"),
    )


def station_quality(metrics: DataFrame) -> DataFrame:
    """Оценка станций по качеству данных (чем ниже значение quality_score, тем лучше)"""
    key_cols = [
        c
        for c in ("temp_c", "humidity_pct", "pressure_hpa", "wind_speed_kmh")
        if c in metrics.columns
    ]
    agg = metrics.groupBy("city_name").agg(
        *[F.avg(F.col(c).isNull().cast("int")).alias(f"null_{c}") for c in key_cols],
        F.count("*").alias("n_obs"),
        F.min("ts").alias("min_ts"),
        F.max("ts").alias("max_ts"),
    )
    return agg.withColumn(
        "quality_score",
        sum(F.col(f"null_{c}") for c in key_cols) / len(key_cols),
    ).orderBy("quality_score")


def discomfort_analysis(metrics: DataFrame) -> DataFrame:
    """Подсчёт индекса комфорта на основе реальной и ощущаемой температуры

    Также возвращает temp_diff_c = temp_c - apparent_temp_c
    wind_chill определяется для T <= 10C and wind >= 4.8 km/h
    heat_index определяется для T >= 27C
    """
    T = F.col("temp_c")
    W = F.col("wind_speed_kmh")
    RH = F.col("humidity_pct")

    # based on JAG/TI (Joint Action Group for Temperature Indices)
    wind_chill = (
        13.12 + 0.6215 * T - 11.37 * F.pow(W, 0.16) + 0.3965 * T * F.pow(W, 0.16)
    )

    # converting degrees Celsius to degrees Fahrenheit
    T_f = T * 9.0 / 5.0 + 32.0
    # based on NWS (Steadman–Rothfusz equation)
    HI_f = (
        -42.379
        + 2.04901523 * T_f
        + 10.14333127 * RH
        - 0.22475541 * T_f * RH
        - 6.83783e-3 * T_f * T_f
        - 5.481717e-2 * RH * RH
        + 1.22874e-3 * T_f * T_f * RH
        + 8.5282e-4 * T_f * RH * RH
        - 1.99e-6 * T_f * T_f * RH * RH
    )
    # Сonversion back to Celsius
    heat_index = (HI_f - 32.0) * 5.0 / 9.0

    df = metrics.withColumn("wind_chill_c", F.when((T <= 10) & (W >= 4.8), wind_chill))
    df = df.withColumn("heat_index_c", F.when(T >= 27.0, heat_index))
    df = df.withColumn("temp_diff_c", F.col("temp_c") - F.col("apparent_temp_c"))
    return df.select(
        "city_name",
        "ts",
        "temp_c",
        "apparent_temp_c",
        "humidity_pct",
        "wind_speed_kmh",
        "wind_chill_c",
        "heat_index_c",
        "temp_diff_c",
    )


def cluster_cities(metrics: DataFrame, n_clusters: int = 5) -> DataFrame:
    """Метод K-средних для анализа годовых климатических профилей городов

    Признаки: средняя температура, средняя влажность, средняя скорость ветра
    Returns: city_name + original features + prediction (кластер).
    """
    profile = (
        metrics.groupBy("city_name")
        .agg(
            F.avg("temp_c").alias("mean_temp"),
            F.avg("humidity_pct").alias("mean_humidity"),
            F.avg("wind_speed_kmh").alias("mean_wind"),
        )
        .dropna()
    )

    assembler = VectorAssembler(
        inputCols=["mean_temp", "mean_humidity", "mean_wind"],
        outputCol="features",
    )
    assembled = assembler.transform(profile)
    kmeans = KMeans(
        k=n_clusters, seed=42, featuresCol="features", predictionCol="cluster"
    )
    return kmeans.fit(assembled).transform(assembled)


def prepare_extreme_weather_dataset(
    metrics: DataFrame, horizon_hours: int = 3
) -> DataFrame:
    """
    Набор данных с обучением для прогнозирования тумана в момент времени ts + horizon_hours.

    label_fog = 1, если visibility_km < 2 в момент времени (ts + horizon_hours), иначе 0
    """
    w_future = (
        Window.partitionBy("city_name")
        .orderBy(F.col("ts").cast("long"))
        .rangeBetween(horizon_hours * 3600, horizon_hours * 3600 + 3599)
    )
    df = metrics.withColumn("future_visibility", F.avg("visibility_km").over(w_future))
    return df.withColumn(
        "label_fog",
        F.when(F.col("future_visibility").isNull(), F.lit(None))
        .when(F.col("future_visibility") < 2.0, F.lit(1.0))
        .otherwise(F.lit(0.0)),
    )


def train_extreme_weather_classifier(dataset: DataFrame) -> tuple:
    """Обучение логистической регрессии для прогнозирования тумана.

    Returns (model, {'auc': float}).
    """
    feature_cols = [
        c
        for c in (
            "temp_c",
            "humidity_pct",
            "pressure_hpa",
            "wind_speed_kmh",
            "visibility_km",
        )
        if c in dataset.columns
    ]
    df = dataset.filter(F.col("label_fog").isNotNull()).dropna(subset=feature_cols)

    assembler = VectorAssembler(
        inputCols=feature_cols, outputCol="features", handleInvalid="skip"
    )
    train, test = df.randomSplit([0.8, 0.2], seed=42)
    lr = LogisticRegression(featuresCol="features", labelCol="label_fog", maxIter=50)
    pipeline = Pipeline(stages=[assembler, lr])
    model = pipeline.fit(train)

    evaluator = BinaryClassificationEvaluator(
        labelCol="label_fog", metricName="areaUnderROC"
    )
    auc = evaluator.evaluate(model.transform(test))
    return model, {"auc": auc}


# =====================================================================
# 3. Создание таблиц с данными для обучения
# =====================================================================

"""
    Исключены поля:
        daily_summary
        loud_cover
        ts
        precip_type
        city_name
        station_id
"""
SUMMARY_FEATURE_COLS = [
    "temp_c",
    "apparent_temp_c",
    "temp_diff_c",
    "humidity_pct",
    "visibility_km",
    "pressure_hpa",
    "wind_speed_kmh",
    "wind_dir_sin",
    "wind_dir_cos",
    "precip_rain",
    "precip_snow",
    "hour",
    "month",
    "day_of_year",
    "pressure_delta_3h",
    "dew_point_c",
]


def _add_summary_features(metrics: DataFrame) -> DataFrame:
    """Добавление поля features для summary классификатора"""
    df = metrics

    # Impute apparent_temp_c with temp_c for sources that lack it
    df = df.withColumn("apparent_temp_c", F.coalesce("apparent_temp_c", "temp_c"))
    df = df.withColumn("temp_diff_c", F.col("temp_c") - F.col("apparent_temp_c"))

    # Cyclic wind direction, neutral fallback
    rad = F.radians("wind_dir_deg")
    df = df.withColumn("wind_dir_sin", F.coalesce(F.sin(rad), F.lit(0.0)))
    df = df.withColumn("wind_dir_cos", F.coalesce(F.cos(rad), F.lit(1.0)))

    # One-hot precip_type
    pt = F.lower(F.trim("precip_type"))
    df = df.withColumn(
        "precip_rain", F.when(pt == "rain", F.lit(1.0)).otherwise(F.lit(0.0))
    )
    df = df.withColumn(
        "precip_snow", F.when(pt == "snow", F.lit(1.0)).otherwise(F.lit(0.0))
    )

    # Temporal features
    df = df.withColumn("hour", F.hour("ts"))
    df = df.withColumn("month", F.month("ts"))
    df = df.withColumn("day_of_year", F.dayofyear("ts"))

    # Pressure delta over last 3 hours
    w3h = (
        Window.partitionBy("city_name")
        .orderBy(F.col("ts").cast("long"))
        .rangeBetween(-3 * 3600, 0)
    )
    df = df.withColumn(
        "pressure_3h_ago", F.first("pressure_hpa", ignorenulls=True).over(w3h)
    )
    df = df.withColumn(
        "pressure_delta_3h",
        F.coalesce(F.col("pressure_hpa") - F.col("pressure_3h_ago"), F.lit(0.0)),
    )

    # Dew point (Magnus formula)
    T = F.col("temp_c")
    RH = F.col("humidity_pct")
    alpha = F.lit(17.27) * T / (F.lit(237.7) + T) + F.log(F.when(RH > 0, RH / 100.0))
    df = df.withColumn("dew_point_c", F.lit(237.7) * alpha / (F.lit(17.27) - alpha))

    return df


def build_summary_features(metrics: DataFrame) -> DataFrame:
    """Сборка таблицы summary_data:
    label = summary
    features = VectorAssembler по полям SUMMARY_FEATURE_COLS.
    """
    df = _add_summary_features(metrics)
    df = df.filter(F.col("summary").isNotNull())

    assembler = VectorAssembler(
        inputCols=SUMMARY_FEATURE_COLS,
        outputCol="features",
        handleInvalid="skip",
    )
    df = df.select(F.col("summary").alias("label"), *SUMMARY_FEATURE_COLS)
    return assembler.transform(df).select("label", "features")


def _part_of_day() -> F.Column:
    """Return a Column categorizing an hour into night/morning/day/evening."""
    h = F.hour("ts")
    return (
        F.when(h.between(0, 5), F.lit("night"))
        .when(h.between(6, 11), F.lit("morning"))
        .when(h.between(12, 17), F.lit("day"))
        .otherwise(F.lit("evening"))
    )

"""
    Исключены поля
        ts (оставлена только дата)
        loud_cover
"""
DAILY_FEATURE_COLS = [
    "temp_min",
    "temp_max",
    "temp_mean",
    "temp_std",
    "humidity_min",
    "humidity_max",
    "humidity_mean",
    "pressure_mean",
    "pressure_evening_minus_morning",
    "wind_max",
    "wind_mean",
    "visibility_min",
    "visibility_mean",
    "precip_rain_share",
    "precip_snow_share",
    "month",
    "day_of_year",
    "summary_night_mode_idx",
    "summary_morning_mode_idx",
    "summary_day_mode_idx",
    "summary_evening_mode_idx",
]


def build_daily_summary_features(metrics: DataFrame) -> DataFrame:
    """Сборка таблицы daily_summary_data:

    Aggregates hourly metrics per (city_name, date):
    - temp: min/max/mean/std
    - humidity: min/max/mean
    - pressure: mean, evening - morning
    - wind: max/mean
    - visibility: min/mean
    - precip_type share (rain/snow)
    - summary mode per part of day (StringIndexer-encoded)
    - month, day_of_year

    """
    df = metrics.withColumn("date", F.to_date("ts"))

    daily = df.groupBy("city_name", "date").agg(
        F.min("temp_c").alias("temp_min"),
        F.max("temp_c").alias("temp_max"),
        F.avg("temp_c").alias("temp_mean"),
        F.stddev("temp_c").alias("temp_std"),
        F.min("humidity_pct").alias("humidity_min"),
        F.max("humidity_pct").alias("humidity_max"),
        F.avg("humidity_pct").alias("humidity_mean"),
        F.avg("pressure_hpa").alias("pressure_mean"),
        F.max("wind_speed_kmh").alias("wind_max"),
        F.avg("wind_speed_kmh").alias("wind_mean"),
        F.min("visibility_km").alias("visibility_min"),
        F.avg("visibility_km").alias("visibility_mean"),
        F.avg(
            F.when(F.lower(F.trim("precip_type")) == "rain", F.lit(1.0)).otherwise(
                F.lit(0.0)
            )
        ).alias("precip_rain_share"),
        F.avg(
            F.when(F.lower(F.trim("precip_type")) == "snow", F.lit(1.0)).otherwise(
                F.lit(0.0)
            )
        ).alias("precip_snow_share"),
        F.first("daily_summary", ignorenulls=True).alias("label"),
    )

    # Pressure evening minus morning
    df_em = df.withColumn("is_morning", F.hour("ts").between(0, 11))
    p_em = (
        df_em.groupBy("city_name", "date")
        .agg(
            F.avg(F.when(F.col("is_morning"), F.col("pressure_hpa"))).alias(
                "p_morning"
            ),
            F.avg(F.when(~F.col("is_morning"), F.col("pressure_hpa"))).alias(
                "p_evening"
            ),
        )
        .withColumn(
            "pressure_evening_minus_morning",
            F.col("p_evening") - F.col("p_morning"),
        )
        .select("city_name", "date", "pressure_evening_minus_morning")
    )
    daily = daily.join(p_em, on=["city_name", "date"], how="left")

    # Mode of summary per part of day
    df_part = df.withColumn("part", _part_of_day()).filter(F.col("summary").isNotNull())
    mode_per_part = (
        df_part.groupBy("city_name", "date", "part", "summary")
        .agg(F.count("*").alias("cnt"))
        .withColumn(
            "rn",
            F.row_number().over(
                Window.partitionBy("city_name", "date", "part").orderBy(F.desc("cnt"))
            ),
        )
        .filter(F.col("rn") == 1)
        .select("city_name", "date", "part", "summary")
    )
    modes_pivoted = (
        mode_per_part.groupBy("city_name", "date")
        .pivot("part")
        .agg(F.first("summary"))
        .withColumnRenamed("night", "summary_night_mode")
        .withColumnRenamed("morning", "summary_morning_mode")
        .withColumnRenamed("day", "summary_day_mode")
        .withColumnRenamed("evening", "summary_evening_mode")
    )
    daily = daily.join(modes_pivoted, on=["city_name", "date"], how="left")

    # Temporal context
    daily = daily.withColumn("month", F.month("date")).withColumn(
        "day_of_year", F.dayofyear("date")
    )

    # Encode mode columns; replace null with sentinel before indexing
    mode_cols = [
        "summary_night_mode",
        "summary_morning_mode",
        "summary_day_mode",
        "summary_evening_mode",
    ]
    for c in mode_cols:
        if c not in daily.columns:
            daily = daily.withColumn(c, F.lit("_unknown_"))
        else:
            daily = daily.withColumn(c, F.coalesce(F.col(c), F.lit("_unknown_")))

    indexers = [
        StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep")
        for c in mode_cols
    ]
    daily = Pipeline(stages=indexers).fit(daily).transform(daily)

    daily = daily.filter(F.col("label").isNotNull())
    assembler = VectorAssembler(
        inputCols=DAILY_FEATURE_COLS, outputCol="features", handleInvalid="skip"
    )
    daily = daily.select(F.col("label"), *DAILY_FEATURE_COLS)
    return assembler.transform(daily).select("label", "features")


# =====================================================================
# Main
# =====================================================================

if __name__ == "__main__":
    metrics_raw = spark.table(METRICS_TABLE)
    logger.info("Loaded %s", METRICS_TABLE)

    audit_schema(metrics_raw)
    metrics = clean_metrics(metrics_raw)
    audit_schema(metrics)

    gaps = analyze_time_gaps(metrics)
    gaps.orderBy(F.desc("missing_months")).show(10, truncate=False)

    sparsity = analyze_sparsity(metrics)
    sparsity.show(truncate=False)

    cities = spark.table(CITIES_TABLE)

    # --- Анализ данных ---
    trends = climate_trends(metrics, cities)
    logger.info("climate_trends: %d rows", trends.count())

    quality = station_quality(metrics)
    quality.show(10, truncate=False)

    discomfort = discomfort_analysis(metrics)
    logger.info("discomfort_analysis: %d rows", discomfort.count())

    clusters = cluster_cities(metrics)
    clusters.groupBy("cluster").count().show()

    extreme_ds = prepare_extreme_weather_dataset(metrics, horizon_hours=3)
    model, eval_metrics = train_extreme_weather_classifier(extreme_ds)
    logger.info("Fog classifier AUC: %.3f", eval_metrics["auc"])

    # --- Пересоздание таблиц с метриками обучения ---
    summary_data = build_summary_features(metrics)
    daily_summary_data = build_daily_summary_features(metrics)

    summary_data.write.mode("overwrite").saveAsTable(SUMMARY_TABLE)
    daily_summary_data.write.mode("overwrite").saveAsTable(DAILY_SUMMARY_TABLE)

    logger.info(
        "Saved %s (rows=%d), %s (rows=%d)",
        SUMMARY_TABLE,
        summary_data.count(),
        DAILY_SUMMARY_TABLE,
        daily_summary_data.count(),
    )
