# Video walkthrough: https://www.youtube.com/watch?v=f4NA5YPGAfU
"""Week 9 project: Extract + Load pipeline from Open-Meteo to Supabase."""

import os
import requests
from dotenv import load_dotenv
from supabase import create_client

load_dotenv()

# --- Configuration ---
LATITUDE = 35.23       # Charlotte, NC
LONGITUDE = -80.84
START_DATE = "2023-01-01"
END_DATE = "2023-12-31"


def get_client():
    """Create and return a Supabase client from environment variables."""
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY")
    if not url or not key:
        raise EnvironmentError("SUPABASE_URL and SUPABASE_KEY must be set in .env")
    return create_client(url, key)


# --- Step 1: Extract ---
def extract():
    """Fetch 2023 daily weather data from Open-Meteo."""
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": [
            "temperature_2m_max",
            "temperature_2m_min",
            "precipitation_sum",
            "wind_speed_10m_max",
        ],
        "timezone": "America/New_York",
    }
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    data = response.json()
    print(f"Fetched {len(data['daily']['time'])} daily records from Open-Meteo")
    return data


# --- Step 2: Transform ---
def transform(data):
    """Convert columnar API response into a list of row dictionaries."""
    daily = data["daily"]
    records = [
        {
            "date":               daily["time"][i],
            "temperature_2m_max": daily["temperature_2m_max"][i],
            "temperature_2m_min": daily["temperature_2m_min"][i],
            "precipitation_sum":  daily["precipitation_sum"][i],
            "wind_speed_10m_max": daily["wind_speed_10m_max"][i],
        }
        for i in range(len(daily["time"]))
    ]
    print(f"Prepared {len(records)} records")
    print(f"First record: {records[0]}")
    print(f"Last record:  {records[-1]}")
    return records

# Q: How many records do you expect for a full year?
# A: 365 (2023 is not a leap year). If the count differs, the API may have
#    returned fewer days due to a rate limit or a partial date range.


# --- Step 3: Load ---
def load(supabase, records):
    """Upsert records into weather_raw."""
    response = (
        supabase.table("weather_raw")
        .upsert(records, on_conflict="date")
        .execute()
    )
    print(f"Upserted {len(response.data)} rows into weather_raw")
    return response.data

# Q: What does re-running the load step tell you about idempotency?
# A: The row count stays at 365 after the second run. Upsert updates existing
#    rows instead of inserting duplicates, so the pipeline is safe to re-run.


# --- Step 4: Verify (Python) ---
def verify(supabase):
    """Print row count, date range, and a spot-check row."""
    count_response = supabase.table("weather_raw").select("date", count="exact").execute()
    print(f"\nTotal rows in weather_raw: {count_response.count}")

    dates_response = supabase.table("weather_raw").select("date").order("date").execute()
    dates = [r["date"] for r in dates_response.data]
    print(f"Earliest date: {dates[0]}")
    print(f"Latest date:   {dates[-1]}")

    spot = supabase.table("weather_raw").select("*").eq("date", "2023-07-04").execute()
    print(f"Row for 2023-07-04: {spot.data}")


# --- Main ---
if __name__ == "__main__":
    data = extract()
    records = transform(data)

    supabase = get_client()
    load(supabase, records)
    verify(supabase)