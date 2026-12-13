"""Week 11 warmup: Prefect orchestration and production patterns."""

# --- Prefect Orchestration ---
# Prefect Question 1
#
# A @task is a single, focused unit of work (like fetching data or running a model). 
# A @flow is the orchestrator that calls tasks in order and manages the overall run.
#
# I would NOT decorate a pure Celsius-to-Fahrenheit conversion function with @task. 
# Prefect tasks are designed for operations with I/O (like API calls, database writes, 
# or file system access) where tracking state, logging, and retries provide value. 
# A pure in-memory math calculation takes microseconds, never fails, and doesn't need 
# to be tracked as a separate step in the UI. It should just be a regular Python function.

# Prefect Question 2
# @task(retries=3, retry_delay_seconds=30)

# Prefect Question 3
#
# To understand why the transform task failed, I would open the Prefect UI at 
# http://localhost:4200 and click on the specific flow run. 
# In the run details, I would click on the red "Failed" transform task. 
# Then, I would open the "Logs" tab. 
# There, I would expect to find the exact Python traceback (the error message) that 
# caused the failure. Because load_raw is Completed, I would know the data was successfully 
# saved before the transform crashed, meaning I don't need to re-fetch it if my code is idempotent.

# --- Production Patterns ---
# Production Question 1
#
# raise_for_status() checks the HTTP response and immediately raises an exception if 
# the status code is 4xx or 5xx. 
# Writing "if response.status_code != 200: print('error')" is a silent failure. The code 
# continues running with empty or broken data, causing downstream tasks to fail mysteriously 
# or save corrupted data to the database.
# If the API returns a 500 error, raise_for_status() will crash the task immediately. Prefect 
# marks it as Failed, and downstream tasks (like load_raw) never run. This is safer because 
# you protect the database from bad data.

# Production Question 2
#
# Using upsert with on_conflict="date" protects the database from duplicate key errors. 
# If the pipeline crashes halfway through transform and I re-run it, the extract and load_raw 
# tasks will run again. Upsert ensures that the 365 raw records are simply updated in place, 
# not duplicated.
# If I had used a plain insert, the second run would immediately crash on the first row with 
# a "duplicate key value violates unique constraint" error, because the dates already exist 
# in the table.

# Production Question 3

from prefect import task
from prefect.logging import get_run_logger

@task
def load_enriched(enrichment_records: list) -> None:
    """Upsert enrichment records and log the result."""
    logger = get_run_logger()
    # logger.info(f"Upserted {len(enrichment_records)} enrichment records.")

# Production Question 4
#
# The incremental check fetches dates already in weather_enriched and skips them. This makes 
# the transform step idempotent. 
# If I removed this check and re-processed all 365 records every time:
# 1. Cost: I would pay OpenAI for 365 API calls on every single run, even if nothing changed.
# 2. Time: The transform step would take 5+ minutes every time, instead of 0 seconds.
# 3. Data Correctness: We would wastefully overwrite the exact same LLM summaries, and if 
# a previous summary was manually fixed by a human, that fix would be erased.

