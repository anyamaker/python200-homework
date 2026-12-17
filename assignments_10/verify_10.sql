-- Query 1: Dates with no enrichment
SELECT w.date
FROM weather_raw w
LEFT JOIN weather_enriched e ON w.date = e.date
WHERE e.date IS NULL
ORDER BY w.date;

-- Result BEFORE transform: 
-- 365 rows. First date: 2023-01-01, Last date: 2023-12-31.

-- Result AFTER transform: 
-- 0 rows (Success. No rows returned).

-- Query 2: Good vs not good
SELECT good_for_running, COUNT(*) AS count
FROM weather_enriched
GROUP BY good_for_running;

-- Result: 
-- good_for_running = False, count = 221
-- good_for_running = True, count = 144

-- Reflection:
-- How did the result of Query 1 change between the two runs? 
-- What does that tell you about the incremental processing in Step 1?
-- Before the script ran, 365 dates had no enrichment. After the script ran, 
-- 0 dates were left. This proves that the incremental processing successfully 
-- fetched only the unprocessed rows and the load step wrote all of them to the database.

-- Does the result of Query 2 match the good-day count your Python code printed in Step 5?
-- Yes, it matches exactly. The Python script printed "Classified 144 good days out of 365", 
-- and the SQL query returned 144 for True and 221 for False (144 + 221 = 365).