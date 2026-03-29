# ============================================================
# business_insights.py — Turn AI output into Business Value
# ============================================================
# This is what separates a student project from a
# professional product. Companies pay thousands for this.
#
# What this file does:
# 1. Competitor Analysis — compare all 5 chains
# 2. Anomaly Detection  — find sudden rating drops
# 3. Aspect Scoring     — food vs service vs price etc.
# 4. Revenue Impact     — translate sentiment to money
# 5. Generate Report    — save everything as JSON
# ============================================================

import pandas as pd
import numpy as np
import pickle
import json
import os
from scipy import stats
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import warnings
warnings.filterwarnings('ignore')

os.makedirs('data/processed', exist_ok=True)

print("=" * 55)
print("RESTAURANT AI — BUSINESS INTELLIGENCE")
print("=" * 55)

# ── STEP 1: Load everything we need ──────────────────────────
print("\n[1/6] Loading data and models...")

df        = pd.read_csv('data/processed/reviews_processed.csv')
df['date']= pd.to_datetime(df['date'])

tfidf     = pickle.load(open('models/tfidf_vectorizer.pkl', 'rb'))
model     = pickle.load(open('models/sentiment_model.pkl',  'rb'))

with open('models/class_info.json') as f:
    class_info = json.load(f)

print(f"      Reviews loaded : {len(df):,}")
print(f"      Chains found   : {df['chain'].unique().tolist()}")

# ── STEP 2: Predict sentiment for ALL reviews ─────────────────
# We run our trained model on every single review
# This gives us AI-powered sentiment for the whole dataset

print("\n[2/6] Running sentiment predictions on all reviews...")
print("      (This takes about 30 seconds...)")

# Transform all text using our saved vectorizer
X_all = tfidf.transform(df['clean_text'].fillna(''))

# Predict class AND probability for each review
df['predicted_sentiment'] = model.predict(X_all)
proba = model.predict_proba(X_all)

# Confidence = probability of the predicted class
df['confidence'] = proba.max(axis=1)

# Positive score = probability of being positive (column index 2)
# We use this for trend analysis — a continuous score is
# more useful than just Positive/Negative
df['positive_score'] = proba[:, 2]

label_map = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}
df['predicted_label'] = df['predicted_sentiment'].map(label_map)

print(f"      ✅ Predictions complete!")
print(f"      Predicted distribution:")
print(df['predicted_label'].value_counts().to_string())

# Save predictions back to CSV
df.to_csv('data/processed/reviews_with_predictions.csv', index=False)
print(f"      ✅ Saved: reviews_with_predictions.csv")

# ── STEP 3: Competitor Analysis ───────────────────────────────
# Compare all 5 chains across multiple dimensions
# This is the CORE of our business intelligence product

print("\n[3/6] Running competitor analysis...")

ASPECTS = ['food', 'service', 'speed', 'cleanliness', 'price', 'ambiance']

competitor_data = {}

for chain in df['chain'].unique():
    chain_df = df[df['chain'] == chain]

    # ── Basic metrics ──────────────────────────────────────
    avg_rating    = float(chain_df['stars'].mean())
    total_reviews = int(len(chain_df))

    # ── Sentiment breakdown ────────────────────────────────
    sentiment_counts = chain_df['predicted_label'].value_counts()
    total            = len(chain_df)

    pct_positive = float(sentiment_counts.get('Positive', 0) / total * 100)
    pct_neutral  = float(sentiment_counts.get('Neutral',  0) / total * 100)
    pct_negative = float(sentiment_counts.get('Negative', 0) / total * 100)

    # ── Aspect scores ──────────────────────────────────────
    # For each aspect, what is the average star rating?
    # This tells us WHERE each chain is strong or weak
    aspect_scores = {}
    for aspect in ASPECTS:
        mask  = chain_df['aspects'].str.contains(aspect, na=False)
        if mask.sum() > 10:
            aspect_scores[aspect] = round(
                float(chain_df[mask]['stars'].mean()), 2
            )
        else:
            aspect_scores[aspect] = round(avg_rating, 2)

    # ── 30-day trend ───────────────────────────────────────
    # Compare recent 30 days vs previous 30 days
    # Positive trend = improving, Negative trend = declining
    cutoff      = df['date'].max() - pd.Timedelta(days=30)
    prev_cutoff = cutoff           - pd.Timedelta(days=30)

    recent_mask = chain_df['date'] >= cutoff
    prev_mask   = (chain_df['date'] >= prev_cutoff) & \
                  (chain_df['date'] <  cutoff)

    recent_avg  = float(chain_df[recent_mask]['stars'].mean()) \
                  if recent_mask.sum() > 0 else avg_rating
    prev_avg    = float(chain_df[prev_mask]['stars'].mean()) \
                  if prev_mask.sum()   > 0 else avg_rating

    trend = round(recent_avg - prev_avg, 3)

    # ── Review velocity ────────────────────────────────────
    # How many reviews in the last 30 days?
    # High velocity = lots of customer activity
    review_velocity = int(recent_mask.sum())

    # ── Average confidence ─────────────────────────────────
    avg_confidence = float(chain_df['confidence'].mean())

    # ── Store everything ───────────────────────────────────
    competitor_data[chain] = {
        'avg_rating':       round(avg_rating, 2),
        'recent_rating':    round(recent_avg, 2),
        'rating_trend':     trend,
        'total_reviews':    total_reviews,
        'review_velocity':  review_velocity,
        'pct_positive':     round(pct_positive, 1),
        'pct_neutral':      round(pct_neutral,  1),
        'pct_negative':     round(pct_negative, 1),
        'aspect_scores':    aspect_scores,
        'avg_confidence':   round(avg_confidence, 3),
    }

    print(f"      {chain:15} | Avg: {avg_rating:.2f} | "
          f"Trend: {trend:+.2f} | "
          f"Pos: {pct_positive:.0f}%")

# ── STEP 4: Revenue Impact Score ──────────────────────────────
# Research shows: 1-star improvement = 5-9% revenue increase
# We estimate revenue impact based on:
#   - Current rating vs 3.0 baseline
#   - Recent trend (improving or declining)
#   - Percentage of negative reviews (each one costs customers)

print("\n[4/6] Calculating revenue impact scores...")

def calculate_revenue_impact(avg_rating, trend, pct_negative):
    """
    Estimate % revenue impact vs a 3.0-star baseline restaurant.

    Formula breakdown:
    - Rating premium  : each star above 3.0 = +5% revenue
    - Trend bonus     : improving trend = extra +10%
    - Churn penalty   : each % of negative reviews = -0.15%

    Example:
    Starbucks: 3.8 stars, +0.1 trend, 25% negative
    = (3.8-3.0)*5 + 0.1*10 + (-25*0.15)
    = 4.0 + 1.0 - 3.75
    = +1.25% revenue impact
    """
    rating_premium = (avg_rating - 3.0) * 5
    trend_bonus    = trend * 10
    churn_penalty  = -(pct_negative * 0.15)

    total = rating_premium + trend_bonus + churn_penalty
    return round(total, 2)

for chain, data in competitor_data.items():
    impact = calculate_revenue_impact(
        data['avg_rating'],
        data['rating_trend'],
        data['pct_negative']
    )
    competitor_data[chain]['revenue_impact'] = impact
    print(f"      {chain:15} | Revenue Impact: {impact:+.2f}%")

# ── STEP 5: Anomaly Detection ─────────────────────────────────
# Detect sudden unexpected drops in ratings
# Uses Z-score statistical method:
#   Z-score = how many standard deviations from the mean
#   Z > 2.0  = unusual (worth investigating)
#   Z > 2.5  = very unusual (HIGH ALERT!)

print("\n[5/6] Running anomaly detection...")

def detect_anomalies(df, chain, window=14, threshold=2.0):
    """
    Find dates where ratings dropped unusually fast.

    How it works:
    1. Calculate 14-day rolling average rating
    2. Calculate Z-score of each data point
    3. Flag points where Z-score > threshold

    Think of it like a smoke alarm —
    it only triggers when something is REALLY wrong
    """
    chain_df = df[df['chain'] == chain].copy()
    chain_df = chain_df.sort_values('date')

    # Daily average rating
    daily_avg = chain_df.groupby('date')['stars'].mean()

    if len(daily_avg) < window + 1:
        return []

    # Rolling mean (smoothed trend)
    rolling = daily_avg.rolling(
        window=window,
        min_periods=5
    ).mean().dropna()

    if len(rolling) < 3:
        return []

    # Z-scores
    z_scores = np.abs(stats.zscore(rolling.values))

    anomalies = []
    for i, (date, z) in enumerate(zip(rolling.index, z_scores)):
        if z > threshold:
            rating_val = float(daily_avg.get(date, 3.0))
            severity   = 'High'   if z > 2.5 else 'Medium'

            anomalies.append({
                'chain':      chain,
                'date':       str(date.date()),
                'avg_rating': round(rating_val, 2),
                'z_score':    round(float(z), 2),
                'severity':   severity,
                'message':    f"{chain} rating anomaly detected "
                              f"(Z={z:.2f}, Rating={rating_val:.2f})"
            })

    return anomalies

all_anomalies = []
for chain in df['chain'].unique():
    anomalies = detect_anomalies(df, chain)
    all_anomalies.extend(anomalies)
    if anomalies:
        print(f"      ⚠️  {chain}: {len(anomalies)} anomalies detected")
    else:
        print(f"      ✅ {chain}: No anomalies")

# ── STEP 6: Generate Final Report ─────────────────────────────
print("\n[6/6] Generating business intelligence report...")

# Find best and worst performers
top_performer  = max(
    competitor_data,
    key=lambda x: competitor_data[x]['avg_rating']
)
most_improved  = max(
    competitor_data,
    key=lambda x: competitor_data[x]['rating_trend']
)
most_at_risk   = min(
    competitor_data,
    key=lambda x: competitor_data[x]['revenue_impact']
)

report = {
    'generated_at':    pd.Timestamp.now().isoformat(),
    'total_reviews':   int(len(df)),
    'chains_analyzed': list(df['chain'].unique()),
    'model_accuracy':  class_info['accuracy'],
    'competitor_data': competitor_data,
    'anomalies':       all_anomalies,
    'summary': {
        'top_performer':  top_performer,
        'most_improved':  most_improved,
        'most_at_risk':   most_at_risk,
        'total_alerts':   len(all_anomalies),
    }
}

with open('data/processed/insights_report.json', 'w') as f:
    json.dump(report, f, indent=2)

print("      ✅ Saved: data/processed/insights_report.json")

# ── Print Final Summary ───────────────────────────────────────
print("\n" + "=" * 55)
print("BUSINESS INTELLIGENCE REPORT")
print("=" * 55)
print(f"\n{'Chain':<15} {'Avg':>6} {'Trend':>8} "
      f"{'Revenue':>10} {'Positive':>10}")
print("-" * 55)

for chain, data in sorted(
    competitor_data.items(),
    key=lambda x: x[1]['avg_rating'],
    reverse=True
):
    print(f"{chain:<15} "
          f"{data['avg_rating']:>6.2f} "
          f"{data['rating_trend']:>+8.3f} "
          f"{data['revenue_impact']:>+9.2f}% "
          f"{data['pct_positive']:>9.1f}%")

print(f"\n🏆 Top Performer : {top_performer}")
print(f"📈 Most Improved : {most_improved}")
print(f"⚠️  Most at Risk  : {most_at_risk}")
print(f"🚨 Total Alerts  : {len(all_anomalies)}")

print("\n" + "=" * 55)
print("COMPLETE!")
print("=" * 55)
print("Next step: python app.py")