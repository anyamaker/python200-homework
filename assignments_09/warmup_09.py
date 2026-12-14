"""Week 9 warmup: Supabase connection, CRUD, and idempotency."""

import os
from datetime import date

from dotenv import load_dotenv
from supabase import create_client


# --- Supabase Connection ---
# Q1
#
# supabase-py needs two pieces of information to connect to a project:
#
# 1. The Project URL — the address the client talks to, in the form
#    https://<project-id>.supabase.co.
# 2. An API key — the anon (public) key or the newer publishable key.
#
# In the Supabase dashboard you find both under Project Settings → API Keys
# (or via the Connect button in the top bar). The Project URL is shown at the
# top of the project overview and in the Data API section.
#
# They should never be hardcoded in a Python script because:
#   - If the script is committed to a public GitHub repo, bots scrape API keys
#     within minutes and can read or modify your database.
#   - Rotating a leaked key means editing every script that hardcoded it.
#   - The same code should work across environments (local, test, prod) by
#     reading different .env files, not by editing source code.


# Q2
def get_client():
    """Create and return a Supabase client from environment variables.

    Raises:
        EnvironmentError: if SUPABASE_URL or SUPABASE_KEY is missing.
    """
    load_dotenv()

    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY")

    if not url:
        raise EnvironmentError(
            "SUPABASE_URL is not set. Create a .env file in the repo root with "
            "SUPABASE_URL=https://<project>.supabase.co"
        )
    if not key:
        raise EnvironmentError(
            "SUPABASE_KEY is not set. Add SUPABASE_KEY=sb_publishable_... "
            "to your .env file."
        )

    return create_client(url, key)


# Q3
#
# Row Level Security (RLS) is a PostgreSQL feature that restricts which rows
# a user can see or modify, based on a policy attached to the table. When RLS
# is enabled, every SELECT, INSERT, UPDATE, and DELETE is checked against the
# policy, and rows that fail the check are invisible or blocked.
#
# In this course we disable RLS on weather_raw and weather_enriched because
# our pipeline connects with the anon/publishable key without a logged-in
# user. With RLS enabled and no policies, PostgreSQL would return zero rows
# for every query -- the pipeline could neither read nor write anything.
#
# In a real-world application you would keep RLS enabled whenever the database
# is accessed directly by end users, for example a multi-tenant SaaS app where
# each user should see only their own rows, or a healthcare app where patients
# can read their own records but not other patients'. The policy is enforced
# by the database itself, not by application code, so it cannot be bypassed
# by a bug in the backend.


# --- supabase-py CRUD ---
# CRUD Q1
def insert_test_record(supabase):
    """Insert one test row into weather_raw with today's date."""
    record = {
        "date":               str(date.today()),
        "temperature_2m_max": 22.5,
        "temperature_2m_min": 12.1,
        "precipitation_sum":  0.0,
        "wind_speed_10m_max": 15.3,
    }
    response = supabase.table("weather_raw").insert(record).execute()
    print("Inserted:", response.data)
    return response


# Q: What would happen if you ran the function twice?
# A: The second run raises an error: "duplicate key value violates unique
#    constraint weather_raw_pkey", because date is the primary key and the
#    insert tries to create a row with a date that already exists.
#
# Q: How would you make it safe to run multiple times?
# A: Use upsert(record, on_conflict="date") instead of insert(record). Upsert
#    inserts if the date is new, updates if the date already exists, so running
#    twice leaves the table in the same state.


# CRUD Q2
def get_records_by_date_range(supabase, start, end):
    """Return all rows from weather_raw where start <= date <= end.

    Args:
        supabase: Supabase client.
        start: Start date string, e.g. "2026-11-01".
        end: End date string, e.g. "2026-11-30".

    Returns:
        List of row dictionaries.
    """
    response = (
        supabase.table("weather_raw")
        .select("*")
        .gte("date", start)
        .lte("date", end)
        .execute()
    )
    return response.data


# CRUD Q3
#
# insert() creates a new row. If a row with the same primary key already exists,
# the database raises a duplicate-key error and nothing is written.
#
# upsert() creates a new row if the key is new, and updates the existing row if
# it is not. You tell it which column to check with on_conflict="date".
#
# When to use each:
# - insert() — for one-time writes where the row is guaranteed to be new.
#   Example: inserting a single test record once, as in Q1.
# - upsert() — for pipeline loads that may run more than once. Example: the
#   Extract + Load script that pulls a year of weather data every day; on the
#   second run the rows already exist, and upsert just refreshes them instead
#   of crashing.


def safe_upsert(supabase, records):
    """Upsert a list of records into weather_raw, using date as conflict key.

    Args:
        supabase: Supabase client.
        records: List of dicts with keys matching weather_raw columns.

    Returns:
        The response data (list of upserted rows).
    """
    response = (
        supabase.table("weather_raw")
        .upsert(records, on_conflict="date")
        .execute()
    )
    print(f"Upserted {len(response.data)} rows into weather_raw")
    return response.data


# --- Idempotency ---
# Idempotency Question 1
#
# Idempotency means that running an operation multiple times produces the same
# result as running it once. For a data pipeline, this matters because scripts
# crash, get restarted, and are scheduled to run repeatedly. Without idempotency,
# a crash followed by a restart can corrupt the data or fail on the second run.
#
# Concrete example:
# A load step inserts 365 rows one by one. It crashes after row 200 because the
# API rate limit is hit. The operator fixes the issue and restarts the script.
# Without idempotency (using plain insert), the second run fails immediately on
# row 1 with a duplicate-key error, because rows 1-200 are already in the table.
# The pipeline never finishes. Or, if the script uses a different key (e.g. an
# auto-increment id), it inserts another 365 rows, and the table ends up with
# 565 rows instead of 365.
#
# With upsert on a natural key (date), the second run starts from row 1, finds
# each row already present, updates it in place, and continues to row 365. The
# table ends up with exactly 365 rows, no duplicates, no errors.


if __name__ == "__main__":
    from datetime import date, timedelta
    
    supabase = get_client()
    print("Client created successfully.\n")

    # CRUD Q1: Insert a test record
    print("--- Running Q1: Insert Test Record ---")
    try:
        insert_test_record(supabase)
    except Exception as e:
        print(f"Skipping insert (record might already exist): {e}")

    # CRUD Q3: Safe Upsert
    print("\n--- Running Q3: Safe Upsert ---")
    today = date.today()
    test_records = [
        {
            "date": str(today),
            "temperature_2m_max": 25.0,
            "temperature_2m_min": 14.0,
            "precipitation_sum": 0.0,
            "wind_speed_10m_max": 12.0,
        }
    ]
    safe_upsert(supabase, test_records)

    # CRUD Q2: Get Records by Date Range (checking the last 30 days)
    print("\n--- Running Q2: Get Records by Date Range ---")
    start_date = str(today - timedelta(days=30))
    end_date = str(today)
    
    rows = get_records_by_date_range(supabase, start_date, end_date)
    print(f"Found {len(rows)} rows between {start_date} and {end_date}:")
    for row in rows:
        print(row)