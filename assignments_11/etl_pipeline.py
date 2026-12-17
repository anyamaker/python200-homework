"""Week 11 Capstone: Full Cloud ETL Pipeline with Prefect."""

import os
import json
import requests
import joblib
import pandas as pd
from dotenv import load_dotenv
from supabase import create_client
from openai import OpenAI
from prefect import task, flow
from weather_model import WeatherClassifier

# --- Global Setup ---
load_dotenv()

supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Load the features the model expects from the Week 4 metadata file
with open("models/weather_classifier_metadata.json") as f:
    metadata = json.load(f)
FEATURES = metadata["features"]

SYSTEM_PROMPT = (
    "You are writing a one-sentence running recommendation for a daily weather summary app. "
    "You will receive weather conditions for a single day and a machine learning prediction "
    "about whether the day is good for running. "
    "Write exactly one sentence — direct, practical, and specific to the conditions. "
    "Do not use bullet points, headers, or phrases like 'Based on the data'."
)

# --- Tasks ---

@task(retries=2, retry_delay_seconds=10)
def extract() -> list:
    """Fetch 2023 daily weather data from Open-Meteo."""
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude":   35.23,
        "longitude": -80.84,
        "start_date": "2023-01-01",
        "end_date":   "2023-12-31",
        "daily":      FEATURES,
        "timezone":  "America/New_York",
    }
    response = requests.get(url, params=params)
    response.raise_for_status()  # Loud failure if API fails

    daily = response.json()["daily"]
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
    print(f"Extracted {len(records)} daily records from Open-Meteo")
    return records


@task(retries=2, retry_delay_seconds=5)
def load_raw(records: list) -> None:
    """Upsert raw records into weather_raw."""
    response = (
        supabase.table("weather_raw")
        .upsert(records, on_conflict="date")
        .execute()
    )
    print(f"Upserted {len(response.data)} rows into weather_raw")


@task
def transform(raw_records: list) -> list:
    """Classify with ML and enrich with LLM."""
    # Incremental check
    already_done = {
        r["date"]
        for r in supabase.table("weather_enriched").select("date").execute().data
    }
    to_process = [r for r in raw_records if r["date"] not in already_done]
    print(f"Records to transform: {len(to_process)} (skipping {len(already_done)} already enriched)")

    if not to_process:
        print("All records already enriched — nothing to do.")
        return []

    # ML classify
    classifier = WeatherClassifier("models/weather_classifier.pkl")
    predictions = classifier.predict(to_process)
    
    good_days = sum(1 for p in predictions if p.label == "good")
    print(f"ML classification complete. Good days: {good_days} / {len(predictions)}")

    enrichment_records = [
        {
            "date":             to_process[i]["date"],
            "good_for_running": pred.label == "good",
            "confidence":       round(pred.probability, 4),
            "llm_summary":      None,
        }
        for i, pred in enumerate(predictions)
    ]

    # LLM enrich
    for i, record in enumerate(enrichment_records):
        raw = to_process[i]
        pred_text = "good for running" if record["good_for_running"] else "not ideal for running"
        user_msg = (
            f"Date: {raw['date']}\n"
            f"High: {raw['temperature_2m_max']}°C, Low: {raw['temperature_2m_min']}°C\n"
            f"Precipitation: {raw['precipitation_sum']} mm\n"
            f"Max wind speed: {raw['wind_speed_10m_max']} km/h\n"
            f"Model prediction: {pred_text} (confidence: {record['confidence']:.0%})"
        )
        try:
            response = openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user",   "content": user_msg},
                ],
                max_tokens=100,
            )
            summary = response.choices[0].message.content.strip()
            record["llm_summary"] = summary if summary else "Recommendation unavailable."
        except Exception as e:
            print(f"  LLM error on {record['date']}: {e}")
            record["llm_summary"] = "Recommendation unavailable."

        if (i + 1) % 50 == 0:
            print(f"  LLM enriched {i + 1} / {len(enrichment_records)} records")

    print(f"Transform complete: {len(enrichment_records)} records enriched")
    return enrichment_records


@task(retries=2, retry_delay_seconds=5)
def load_enriched(enrichment_records: list) -> None:
    """Upsert enriched records into weather_enriched."""
    if not enrichment_records:
        print("No new enrichment records to load.")
        return

    response = (
        supabase.table("weather_enriched")
        .upsert(enrichment_records, on_conflict="date")
        .execute()
    )
    print(f"Upserted {len(response.data)} rows into weather_enriched")


# --- Flow ---

@flow(log_prints=True)
def etl_pipeline():
    """Orchestrate the full ETL pipeline."""
    raw_records = extract()
    load_raw(raw_records)
    enrichment_records = transform(raw_records)
    load_enriched(enrichment_records)
    print("Pipeline complete.")


if __name__ == "__main__":
    etl_pipeline()

# Video walkthrough: https://youtu.be/F6xutElVkqM