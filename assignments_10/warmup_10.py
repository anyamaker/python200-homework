"""Week 10 warmup: ML vs LLM, prompt design, and Prefect."""

# --- ML vs. LLM in Pipelines ---
# ML/LLM Question 1
#
# The ML classifier produces a binary label ("good" or "skip") and a confidence 
# probability for structured, numeric weather data. It is fast, deterministic, cheap, 
# and reproducible, but it cannot explain its reasoning in plain language.
#
# The LLM produces a natural-language recommendation (one sentence) based on the 
# weather features and the classifier's prediction. It is good at explaining and 
# generating readable text, but it is slower, more expensive, and less mathematically 
# precise.
#
# If we swapped them:
# - Asking the LLM to make the binary prediction would be expensive, slow, and less 
#   reliable (it might hallucinate or misread the numbers).
# - Asking the ML model to write a recommendation would fail completely, because it 
#   only outputs numbers and classes, not text.
#
# They complement each other: the ML model makes the reliable decision, and the LLM 
# translates that decision into a human-friendly explanation.

# ML/LLM Question 2
#
# 1. Converting a date string like "2023-07-04" to day-of-week:
#    Deterministic code. Python's datetime library does this perfectly and instantly. 
#    No machine learning or LLM is needed.
#
# 2. Classifying a job posting as "entry-level", "mid-level", or "senior" based on freeform text:
#    LLM. This requires reading comprehension and understanding context, which rule-based 
#    code struggles with and ML models need a large labeled dataset to handle well.
#
# 3. Predicting customer churn given 15 numeric features and a labeled training dataset:
#    ML model. This is classic tabular classification. Structured numeric input, binary 
#    output, labeled data — the exact case where ML shines.
#
# 4. Normalizing inconsistent city names ("NYC", "New York City", "New York, NY") to a canonical form:
#    LLM (or a very large dictionary of rules). If there are millions of possible messy strings, 
#    an LLM is great at understanding that these all mean the same place. A simple mapping 
#    dictionary could work for a few, but fails at scale.
#
# 5. Summing a column of revenue figures:
#    Deterministic code. Pure math. LLMs are terrible at math, and ML models are not 
#    calculators. Just use Python's sum() function.

# ML/LLM Question 3
#
# Incremental processing means the pipeline only processes records that have not 
# been processed yet, instead of re-processing everything from scratch on every run.
#
# It is important because:
# - Cost: Calling the LLM API for 365 records on every single run would cost 
#   money and time unnecessarily. With incremental processing, the second run does 
#   nothing (or only handles new data).
# - Data correctness: If we re-processed everything, we would either hit duplicate 
#   key errors (if using insert) or wastefully overwrite data that is already correct. 
#   If the script failed halfway through, we want to resume from where we left off, 
#   not start over.
#
# If the transform script re-processed all 365 records every time:
# - API cost would multiply by the number of runs (e.g., 10 runs = 3650 API calls).
# - Latency would be much higher (waiting for the LLM on every single run).
# - We might overwrite manual fixes or lose track of which records failed previously.
#   Incremental processing ensures each record is handled once, and the pipeline 
#   advances forward.

# --- Prompt Design ---
# Prompt Question 1

# Alternative system prompt asking for exactly two sentences:
#
# "You are writing a two-sentence running recommendation for a daily weather summary app. 
# You will receive weather conditions for a single day and a machine learning prediction 
# about whether the day is good for running. 
# Write exactly two sentences: the first sentence must state whether the day is good or 
# not ideal for running, and the second sentence must explain the reasoning based on the 
# weather conditions (temperature, precipitation, wind). 
# Do not use bullet points, headers, or phrases like 'Based on the data'."

# What would you need to change in the validation logic?
# The current validation heuristic rejects responses with more than two sentences 
# by splitting on "." and checking if the length is greater than 2. 
# To validate exactly two sentences, we would change the logic to require 
# len(sentences) == 2 (and handle edge cases where a period is used for abbreviations 
# like "e.g." or decimals like "15.5"). A more robust way would be to count sentences 
# using a regex or a natural language library, but a simple `.split('.')` with a check 
# for exactly two non-empty strings would be enough for this constrained prompt.

# Prompt Question 2

import time


def call_with_retry(client, messages, max_retries=3):
    """Call the OpenAI API and retry on failure.

    Args:
        client: OpenAI client instance.
        messages: List of message dicts for the API.
        max_retries: How many attempts to make before giving up.

    Returns:
        The response text, or None if all attempts fail.
    """
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                max_tokens=100,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"Attempt {attempt + 1} failed: {e}")
            if attempt < max_retries - 1:
                time.sleep(2)
    return None

# When to use this in a production pipeline:
# You use retries when calling external services like APIs, because temporary network 
# blips, rate limits, or 500-level server errors are common. In a pipeline of 365 records, 
# if the 100th API call fails due to a timeout, you do not want the entire pipeline to 
# crash. A retry attempts the exact same call a few seconds later, giving the network 
# time to recover. If all retries fail, the function returns None, and the pipeline can 
# log the error and move on to the next record gracefully.

