# ============================================================
# scraper.py — Data Collection
# This file collects restaurant reviews
# We use synthetic data generator for portfolio demo
# Real companies use this same approach with Yelp API
# ============================================================

import pandas as pd
import numpy as np
import os
import random
from datetime import datetime, timedelta

# ── Set random seeds for reproducibility ─────────────────────
# This means every time you run this, you get the SAME data
# Important for reproducible ML experiments
np.random.seed(42)
random.seed(42)

# ── Define our 5 restaurant chains ───────────────────────────
# Each chain has a base rating and review volume
# Base rating = what customers typically give this chain
CHAINS = {
    "McDonald's": {"base_rating": 3.2, "volume": 0.30},
    "Starbucks":  {"base_rating": 3.8, "volume": 0.25},
    "Subway":     {"base_rating": 3.5, "volume": 0.20},
    "Pizza Hut":  {"base_rating": 3.3, "volume": 0.15},
    "KFC":        {"base_rating": 3.1, "volume": 0.10},
}

# ── Review templates by sentiment ────────────────────────────
# Positive = 4-5 stars, Negative = 1-2 stars, Neutral = 3 stars

POSITIVE_REVIEWS = [
    "The food was absolutely delicious and arrived fresh and hot!",
    "Amazing service today. Staff were friendly and very helpful.",
    "Quick service and the food was exactly what I ordered. Great!",
    "Best {chain} I have visited in years. Highly recommend!",
    "Clean restaurant, friendly staff, and great tasting food.",
    "Food came out fast and tasted amazing. Will definitely return.",
    "The staff were super friendly and the food quality was great.",
    "Great value for money. Food was fresh and service was quick.",
    "Lovely experience. Everything was perfect from start to finish.",
    "Really impressed with the quality. The food was hot and tasty.",
]

NEGATIVE_REVIEWS = [
    "Had to wait 25 minutes for a simple order. Completely unacceptable.",
    "Food was cold when it arrived. Very disappointing experience.",
    "The restaurant was dirty and the tables were not cleaned.",
    "Staff were rude and completely unhelpful when I complained.",
    "Got my order completely wrong twice. Will not be coming back.",
    "Overpriced for the quality of food they are serving here.",
    "Very disappointing experience. The food tasted stale and cold.",
    "The bathroom was disgusting. Serious hygiene concerns here.",
    "Waited 30 minutes and they still got the order wrong. Terrible.",
    "Food was undercooked and the service was shockingly bad.",
]

NEUTRAL_REVIEWS = [
    "Average experience overall. Nothing special but nothing terrible.",
    "It is okay for a quick meal when you are in a hurry.",
    "Standard {chain} experience. Exactly what you would expect.",
    "Food was fine but nothing memorable about the visit.",
    "Decent place for a fast meal. Would not go out of my way.",
    "Typical fast food experience. Met basic expectations.",
    "Not bad but not great either. Pretty average all round.",
]

# ── Aspect keywords ───────────────────────────────────────────
# Each review will mention one or more of these aspects
# This is what makes our NLP model POWERFUL
# We can say "food was great BUT service was terrible"

ASPECTS = ['food', 'service', 'speed', 'cleanliness', 'price', 'ambiance']

# ── Cities ────────────────────────────────────────────────────
CITIES = [
    'New York', 'Los Angeles', 'Chicago', 'Houston',
    'London', 'Toronto', 'Sydney', 'Dubai', 'Singapore'
]

# ── Main data generation function ─────────────────────────────
def generate_reviews(n_reviews=50000):
    """
    Generate realistic synthetic restaurant reviews.

    Why synthetic data?
    - No API keys needed
    - No rate limits
    - Perfect for portfolio demos
    - Same ML techniques apply to real data

    Args:
        n_reviews: how many reviews to generate

    Returns:
        pandas DataFrame with all reviews
    """

    print(f"Generating {n_reviews:,} reviews...")
    print("This takes about 30 seconds...")

    records = []
    end_date   = datetime.now()
    start_date = end_date - timedelta(days=3 * 365)  # 3 years of data

    for i in range(n_reviews):

        # ── Pick a chain based on volume weights ──────────────
        chain = np.random.choice(
            list(CHAINS.keys()),
            p=[c['volume'] for c in CHAINS.values()]
        )

        base = CHAINS[chain]['base_rating']

        # ── Generate star rating ──────────────────────────────
        # Normal distribution around base rating
        # std=1.2 means most ratings are within 1.2 stars of base
        stars = int(np.clip(
            np.random.normal(base, 1.2), 1, 5
        ))

        # ── Pick review text based on stars ───────────────────
        if stars >= 4:
            text = random.choice(POSITIVE_REVIEWS)
        elif stars <= 2:
            text = random.choice(NEGATIVE_REVIEWS)
        else:
            text = random.choice(NEUTRAL_REVIEWS)

        # Replace {chain} placeholder with actual chain name
        text = text.replace('{chain}', chain)

        # ── Simulate a CRISIS period for KFC ─────────────────
        # Between 300-500 days ago, KFC had a "quality crisis"
        # This creates an interesting pattern for anomaly detection!
        days_ago = random.randint(0, 3 * 365)
        if chain == 'KFC' and 300 < days_ago < 500:
            stars = max(1, stars - 2)
            text   = random.choice(NEGATIVE_REVIEWS)

        # ── Simulate IMPROVEMENT for Starbucks recently ───────
        # Last 60 days, Starbucks improved their service
        if chain == 'Starbucks' and days_ago < 60:
            stars = min(5, stars + 1)
            text   = random.choice(POSITIVE_REVIEWS)

        # ── Generate random date ──────────────────────────────
        review_date = end_date - timedelta(days=days_ago)

        # ── Pick random aspect ────────────────────────────────
        aspect = random.choice(ASPECTS)

        # ── Add review to records ─────────────────────────────
        records.append({
            'review_id':  f"rev_{i:06d}",
            'chain':      chain,
            'stars':      stars,
            'text':       text,
            'date':       review_date.strftime('%Y-%m-%d'),
            'city':       random.choice(CITIES),
            'useful':     random.randint(0, 20),
            'aspect':     aspect,
        })

        # ── Progress update every 10,000 reviews ─────────────
        if (i + 1) % 10000 == 0:
            print(f"  Generated {i+1:,} reviews...")

    df = pd.DataFrame(records)

    # ── Print summary ─────────────────────────────────────────
    print(f"\n✅ Generation complete!")
    print(f"Total reviews    : {len(df):,}")
    print(f"Date range       : {df['date'].min()} to {df['date'].max()}")
    print(f"\nReviews per chain:")
    print(df['chain'].value_counts().to_string())
    print(f"\nStar distribution:")
    print(df['stars'].value_counts().sort_index().to_string())

    return df


# ── Run when executed directly ────────────────────────────────
if __name__ == '__main__':

    # Create output folder if it doesn't exist
    os.makedirs('data/raw', exist_ok=True)

    # Generate reviews
    df = generate_reviews(n_reviews=50000)

    # Save to CSV
    output_path = 'data/raw/reviews_raw.csv'
    df.to_csv(output_path, index=False)

    print(f"\n✅ Saved to {output_path}")
    print(f"File size: {os.path.getsize(output_path) / 1024 / 1024:.1f} MB")