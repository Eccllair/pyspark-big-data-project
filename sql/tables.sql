CREATE EXTERNAL TABLE IF NOT EXISTS analytics.metrics (
    station_id          STRING,
    city_name           STRING,
    ts                  TIMESTAMP,
    season              STRING,
    temp_c              DOUBLE,
    min_temp_c          DOUBLE,
    max_temp_c          DOUBLE,
    apparent_temp_c     DOUBLE,
    humidity_pct        DOUBLE,
    precipitation_mm    DOUBLE,
    snow_depth_mm       DOUBLE,
    wind_speed_kmh      DOUBLE,
    wind_dir_deg        DOUBLE,
    peak_wind_gust_kmh  DOUBLE,
    pressure_hpa        DOUBLE,
    visibility_km       DOUBLE,
    loud_cover          DOUBLE,
    sunshine_total_min  DOUBLE,
    summary             STRING,
    daily_summary       STRING,
    precip_type         STRING
)
STORED AS PARQUET
LOCATION 'hdfs:///user/student35020/analytics/metrics';

CREATE EXTERNAL TABLE IF NOT EXISTS analytics.cities (
    station_id          STRING,
    city_name           STRING,
    country             STRING,
    state               STRING,
    iso2                STRING,
    iso3                STRING,
    latitude            DOUBLE,
    longitude           DOUBLE
)
STORED AS PARQUET
LOCATION 'hdfs:///user/student35020/analytics/cities';

CREATE EXTERNAL TABLE IF NOT EXISTS analytics.countries (
    country             STRING,
    native_name         STRING,
    iso2                STRING,
    iso3                STRING,
    population          BIGINT,
    area                DOUBLE,
    capital             STRING,
    capital_lat         DOUBLE,
    capital_lng         DOUBLE,
    region              STRING,
    continent           STRING
)
STORED AS PARQUET
LOCATION 'hdfs:///user/student35020/analytics/countries';