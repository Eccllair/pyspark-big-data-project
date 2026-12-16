import asyncio
import getpass
import logging
from pathlib import Path

import kagglehub
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

# from config.settings import ProjectSettings

logger = logging.getLogger("KaggleLoader")
logging.basicConfig(level=logging.INFO)
# settings = ProjectSettings()
# user = settings.USER
user = getpass.getuser()

# spark = (
#     SparkSession.builder.appName("kaggle-to-hdfs-hive")
#     # .remote(f"sc://{settings.HOST}:15002")
#     .config("hive.metastore.uris", settings.METASTORE)
#     .enableHiveSupport()
#     .getOrCreate()
# )
spark.conf.set("spark.sql.parquet.int96RebaseModeInWrite", "LEGACY")

###---------------------------###
# Функции загрузки данных
###---------------------------###


def kaggle_to_hdfs(handle: str) -> dict[str, DataFrame]:
    path = kagglehub.dataset_download(handle)
    dataset_key = handle.replace("/", "__")
    hdfs_out = f"hdfs:///user/{user}/kaggle/{dataset_key}"
    res = {}
    for obj in Path(path).iterdir():
        if not obj.is_file():
            continue

        obj_uri = obj.resolve().as_uri()
        target = f"{hdfs_out}/{obj.name}"
        df: DataFrame | None = None

        match obj.suffix.lower():
            case ".csv":
                df = spark.read.csv(obj_uri, header=True, inferSchema=True)
                df.write.mode("overwrite").option("header", True).csv(target)
            case ".ssv":
                df = spark.read.csv(obj_uri, header=True, inferSchema=True, sep=";")
                df.write.mode("overwrite").option("header", True).option(
                    "sep", ";"
                ).csv(target)
            case ".json":
                df = spark.read.json(obj_uri)
                df.write.mode("overwrite").json(target)
            case ".avro":
                df = spark.read.format("avro").load(obj_uri)
                df.write.format("avro").mode("overwrite").save(target)
            case ".parquet":
                df = spark.read.load(obj_uri)
                df.write.mode("overwrite").parquet(target)
            case _:
                logger.error("Unsupported format: %s", obj.suffix)
                continue

        res[f"{handle}::{obj.name}"] = df
    return res


async def kaggles_to_hdfs(handles: list[str]) -> list[dict[str, DataFrame]]:
    return await asyncio.gather(
        *[asyncio.to_thread(kaggle_to_hdfs, handle) for handle in handles]
    )


###---------------------------###
# Вспомогательные функции
###---------------------------###


def _flat_to_list(df_list: list[dict[str, DataFrame]]) -> list[DataFrame]:
    return [df for df_d in df_list for df in df_d.values()]


def _flat_to_dict(df_list: list[dict[str, DataFrame]]) -> dict[str, DataFrame]:
    return {k: df for df_d in df_list for k, df in df_d.items()}


def _pick(raw: dict[str, DataFrame], name: str) -> DataFrame:
    for key, value in raw.items():
        if key.endswith(f"::{name}"):
            return value
    raise KeyError(f"Dataset file not found: {name}")


def _rename(df: DataFrame, mapping: dict[str, str]) -> DataFrame:
    for old, new in mapping.items():
        if old in df.columns:
            df = df.withColumnRenamed(old, new)
    return df

def _table_columns(table_name: str) -> list[str]:
    rows = spark.sql(f"DESCRIBE {table_name}").collect()
    return [
        row.col_name
        for row in rows
        if row.col_name and not row.col_name.startswith("#")
    ]

def _write_to_hive(df: DataFrame, table_name: str) -> None:
    cols = _table_columns(table_name)
    df.select(*cols).write.mode("append").insertInto(table_name)


###---------------------------###
# Подготовка метрик к объединению
###---------------------------###


def _metrics_prasad(df: DataFrame) -> DataFrame:
    df = _rename(
        df,
        {
            "Location": "city_name",
            "Date_Time": "dt",
            "Temperature_C": "temp_c",
            "Humidity_pct": "humidity_pct",
            "Precipitation_mm": "precipitation_mm",
            "Wind_Speed_kmh": "wind_speed_kmh",
        },
    )
    return df.withColumn("ts", F.to_timestamp(F.col("dt"))).drop("dt")


def _metrics_muthuj(df: DataFrame) -> DataFrame:
    df = _rename(
        df,
        {
            "Formatted Date": "dt",
            "Summary": "summary",
            "Precip Type": "precip_type",
            "Temperature (C)": "temp_c",
            "Apparent Temperature (C)": "apparent_temp_c",
            "Humidity": "humidity_pct",
            "Wind Speed (km/h)": "wind_speed_kmh",
            "Wind Bearing (degrees)": "wind_dir_deg",
            "Visibility (km)": "visibility_km",
            "Loud Cover": "loud_cover",
            "Pressure (millibars)": "pressure_hpa",
            "Daily Summary": "daily_summary",
        },
    )
    # Формат даты: "2006-04-01 00:00:00.000 +0200"
    df = df.withColumn(
        "ts",
        F.to_timestamp(F.col("dt"), "yyyy-MM-dd HH:mm:ss.SSS Z"),
    ).drop("dt")
    return df.withColumn("humidity_pct", F.col("humidity_pct") * F.lit(100.0))


def _metrics_daily(df: DataFrame) -> DataFrame:
    df = _rename(
        df,
        {
            "date": "dt",
            "avg_temp_c": "temp_c",
            "avg_wind_dir_deg": "wind_dir_deg",
            "avg_wind_speed_kmh": "wind_speed_kmh",
            "avg_sea_level_pres_hpa": "pressure_hpa",
        },
    )
    return df.withColumn("ts", F.col("dt").cast("timestamp")).drop("dt")


###---------------------------###
# Самостоятельный запуск
###---------------------------###

if __name__ == "__main__":
    spark.sql("CREATE DATABASE IF NOT EXISTS analytics")

    # raw = _flat_to_dict(
    #     asyncio.run(
    #         kaggles_to_hdfs(
    #             [
    #                 "prasad22/weather-data",
    #                 "muthuj7/weather-dataset",
    #                 "guillemservera/global-daily-climate-data",
    #             ]
    #         )
    #     )
    # )
    raw = {
        "prasad22/weather-data::weather_data.csv": spark.read.csv("hdfs:///user/student35020/kaggle/prasad22__weather-data/weather_data.csv", header=True, inferSchema=True),
        "muthuj7/weather-dataset::weatherHistory.csv": spark.read.csv("hdfs:///user/student35020/kaggle/muthuj7__weather-dataset/weatherHistory.csv", header=True, inferSchema=True),
        "global-daily-climate-data/data::cities.csv": spark.read.csv("hdfs:///user/student35020/kaggle/guillemservera__global-daily-climate-data/cities.csv", header=True, inferSchema=True),
        "global-daily-climate-data/data::countries.csv": spark.read.csv("hdfs:///user/student35020/kaggle/guillemservera__global-daily-climate-data/countries.csv", header=True, inferSchema=True),
        "global-daily-climate-data/data::daily_weather.parquet": spark.read.load("hdfs:///user/student35020/kaggle/guillemservera__global-daily-climate-data/daily_weather.parquet"),
    }

    metrics = (
        _metrics_prasad(_pick(raw, "weather_data.csv"))
        .unionByName(
            _metrics_muthuj(_pick(raw, "weatherHistory.csv")),
            allowMissingColumns=True,
        )
        .unionByName(
            _metrics_daily(_pick(raw, "daily_weather.parquet")),
            allowMissingColumns=True,
        )
    )
    cities = _pick(raw, "cities.csv")
    countries = _pick(raw, "countries.csv")

    _write_to_hive(metrics, "analytics.metrics")
    _write_to_hive(cities, "analytics.cities")
    _write_to_hive(countries, "analytics.countries")
    # metrics.write.mode("append").saveAsTable("analytics.metrics")
    # cities.write.mode("append").saveAsTable("analytics.cities")
    # countries.write.mode("append").saveAsTable("analytics.countries")
