-- Query 1: Raw table summary
SELECT 
    COUNT(*) AS total_rows, 
    MAX(loaded_at) AS most_recent_load
FROM weather_raw;

-- Result:
-- total_rows | most_recent_load
-- 365        | 2026-11-28 17:52:55.465972+00

-- Query 2: Enriched table summary
SELECT 
    COUNT(*) AS total_rows, 
    MAX(enriched_at) AS most_recent_enrichment,
    ROUND(
        (SELECT COUNT(*) FROM weather_enriched WHERE good_for_running = true) * 100.0 / COUNT(*), 
        1
    ) AS good_percentage
FROM weather_enriched;

-- Result:
-- total_rows | most_recent_enrichment          | good_percentage
-- 365        | 2026-12-13 01:47:30.470477+00   | 39.5

-- Reflection:
-- 1. Are the timestamps from the pipeline run you just finished? Explain why or why not.
-- The enriched_at is from today, but the loaded_at is from November 28 (Week 9). This is because 
-- the load_raw task used upsert. Since the 365 dates already existed in the table from Week 9, 
-- upsert updated those existing rows rather than inserting new ones. The DEFAULT now() constraint 
-- only applies when a brand new row is inserted, so the original loaded_at timestamp was preserved.
-- The transform task skipped 0 records because I manually deleted the weather_enriched table 
-- before running, so all 365 records were treated as new.
--
-- 2. Is your percentage of good days for running what you expected for your city? 
-- Yes, it is 39.5%. This matches the ML classifier's output (144 good days out of 365), 
-- and it makes sense for Charlotte, NC, where weather conditions aren't always ideal for running.