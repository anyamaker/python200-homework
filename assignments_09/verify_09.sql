-- Query 1: Row count and date range
SELECT
    COUNT(*)      AS total_rows,
    MIN(date)     AS earliest_date,
    MAX(date)     AS latest_date
FROM weather_raw;

-- Result: total_rows=365, earliest_date=2023-01-01, latest_date=2023-12-31


-- Query 2: Rows with NULL in at least one weather column
SELECT COUNT(*) AS rows_with_nulls
FROM weather_raw
WHERE temperature_2m_max IS NULL
   OR temperature_2m_min IS NULL
   OR precipitation_sum  IS NULL
   OR wind_speed_10m_max IS NULL;

-- Result: rows_with_nulls=0


-- Reflection:
-- Do your SQL results match your Python results from Step 4?
-- Yes. Python showed 365 rows, earliest 2023-01-01, latest 2023-12-31,
-- and SQL showed the same numbers.
--
-- Is the row count exactly what you expected for one year of daily data?
-- Is the latest date what you expected? If either is different, explain why.
-- Yes, 365 is correct for a non-leap year (2023). The latest date is
-- 2023-12-31, which is what I expected.