# Video walkthrough: https://youtu.be/SYjbD2N47E0
"""Week 10 project: Double-Transform Pipeline orchestrated with Prefect."""

import os
from dotenv import load_dotenv
from supabase import create_client
from openai import OpenAI
from prefect import task, flow
from weather_model import WeatherClassifier

load_dotenv()

# --- Global Setup ---
supabase = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
classifier = WeatherClassifier("models/weather_classifier.pkl")

SYSTEM_PROMPT = (
    "You are writing a one-sentence running recommendation for a daily weather summary app. "
    "You will receive weather conditions for a single day and a machine learning prediction "
    "about whether the day is good for running. "
    "Write exactly one sentence — direct, practical, and specific to the conditions. "
    "Do not use bullet points, headers, or phrases like 'Based on the data'."
)

def make_user_message(row, good_for_running, confidence):
    prediction_text = "good for running" if good_for_running else "not ideal for running"
    return (
        f"Date: {row['date']}\n"
        f"High: {row['temperature_2m_max']}°C, Low: {row['temperature_2m_min']}°C\n"
        f"Precipitation: {row['precipitation_sum']} mm\n"
        f"Max wind speed: {row['wind_speed_10m_max']} km/h\n"
        f"Model prediction: {prediction_text} (confidence: {confidence:.0%})"
    )

# --- Tasks ---

@task
def read_new_records():
    """Fetch raw data and filter out dates already processed."""
    raw_rows = supabase.table("weather_raw").select("*").execute().data
    already_done = {r["date"] for r in supabase.table("weather_enriched").select("date").execute().data}
    to_process = [r for r in raw_rows if r["date"] not in already_done]
    print(f"Raw records: {len(raw_rows)} | Already enriched: {len(already_done)} | To process: {len(to_process)}")
    return to_process

@task
def classify(records):
    """Run the ML model and build base enrichment records."""
    if not records:
        return []
    
    predictions = classifier.predict(records)
    enrichment_records = []
    
    for row, pred in zip(records, predictions):
        enrichment_records.append({
            "date": row["date"],
            "good_for_running": pred.label == "good",
            "confidence": round(pred.probability, 4),
            "llm_summary": None
        })
        
    good_count = sum(1 for r in enrichment_records if r["good_for_running"])
    confidences = [r["confidence"] for r in enrichment_records]
    print(f"Classified {good_count} good days out of {len(enrichment_records)}. Confidence range: {min(confidences):.2f} - {max(confidences):.2f}")
    return enrichment_records

@task
def enrich(enrichment_records, raw_records):
    """Call the LLM to add a one-sentence summary to each record."""
    if not enrichment_records:
        return []
        
    raw_by_date = {r["date"]: r for r in raw_records}
    
    for i, record in enumerate(enrichment_records):
        raw = raw_by_date[record["date"]]
        user_msg = make_user_message(raw, record["good_for_running"], record["confidence"])
        
        try:
            response = openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                max_tokens=100,
            )
            summary = response.choices[0].message.content.strip()
            
            # Simple validation: if empty or more than 2 sentences, use fallback
            sentences = [s for s in summary.split(".") if s.strip()]
            if not summary or len(sentences) > 2:
                record["llm_summary"] = "Recommendation unavailable."
            else:
                record["llm_summary"] = summary
                
        except Exception as e:
            print(f"API error on {record['date']}: {e}")
            record["llm_summary"] = "Recommendation unavailable."

        if (i + 1) % 50 == 0:
            print(f"Enriched {i + 1} / {len(enrichment_records)} records...")
            
    return enrichment_records

@task
def load(enrichment_records):
    """Upsert the enriched records into the database."""
    if not enrichment_records:
        return 0
    response = supabase.table("weather_enriched").upsert(enrichment_records, on_conflict="date").execute()
    return len(response.data)

@task
def verify():
    """Print verification stats from the database."""
    count_res = supabase.table("weather_enriched").select("date", count="exact").execute()
    print(f"\nTotal rows in weather_enriched: {count_res.count}")

    good_res = supabase.table("weather_enriched").select("date", count="exact").eq("good_for_running", True).execute()
    print(f"Good for running days: {good_res.count}")

    samples = supabase.table("weather_enriched").select("*").limit(5).execute().data
    print("\nSample enriched rows:")
    for row in samples:
        print(f"  {row['date']} | good={row['good_for_running']} | conf={row['confidence']:.2f}")
        print(f"  Summary: {row['llm_summary']}")

# Q (Step 5): Evaluate the LLM summaries.
# Strong summary: "2023-01-01 | good=True" -> "Today is excellent for running with mild temperatures, 
# light winds, and minimal chance of rain." This is accurate, directly addresses the weather data, 
# and is concise.
# Weak summary: "2023-01-02 | good=True" -> "Recommendation unavailable." 
# This was likely caused by the sentence-count validation failing. The LLM might have generated 
# a response with a decimal number like "15.5°C" which my basic `.split(".")` incorrectly counted 
# as multiple sentences, triggering the fallback string.

# --- Flow ---

@flow(log_prints=True)
def double_transform_flow():
    """The main orchestrator."""
    raw_records = read_new_records()
    
    if not raw_records:
        print("Nothing to do — all records already enriched.")
        return

    enrichment_records = classify(raw_records)
    enrichment_records = enrich(enrichment_records, raw_records)
    
    count = load(enrichment_records)
    print(f"\nSuccessfully upserted {count} records into weather_enriched.")
    
    verify()

if __name__ == "__main__":
    double_transform_flow()

# --- Reflection ---
# 1. My classifier was trained on Charlotte data. If I loaded a different city 
# in Week 9, the predictions might be inaccurate because the model learned 
# Charlotte's specific climate patterns. A 20°C day in Charlotte might be 
# "good for running," but in a desert city, the model might misjudge it.
# 
# 2. The LLM is purely additive. It only receives the prediction and weather 
# data as input and writes text. It cannot override the binary decision. 
# The implication is that if the ML model makes a wrong call, the LLM will 
# confidently explain the wrong decision, but the underlying truth remains the ML model.
# 
# 3. If I ran this on 50,000 records, latency would be my main concern. 
# Calling the API one by one would take hours. I would address this by using 
# OpenAI's Batch API or adding concurrency (async/await) to send multiple requests at once.

