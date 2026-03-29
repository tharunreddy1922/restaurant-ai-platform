# ============================================================
# preprocess.py — Clean Data + EDA + Feature Engineering
# ============================================================
# This file does 3 things:
# 1. EDA — Explore and understand our data with charts
# 2. Clean — Remove noise from review text
# 3. Feature Engineer — Extract useful info (aspects, sentiment labels)
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend — saves files without popup
import seaborn as sns
from wordcloud import WordCloud
import re
import os
import warnings
warnings.filterwarnings('ignore')

# ── Create output folders ─────────────────────────────────────
os.makedirs('data/processed', exist_ok=True)
os.makedirs('notebooks',      exist_ok=True)

print("=" * 55)
print("RESTAURANT AI — DATA PREPROCESSING + EDA")
print("=" * 55)

# ── STEP 1: Load the raw data ─────────────────────────────────
# This is the CSV we generated in scraper.py
print("\n[1/7] Loading raw data...")
df = pd.read_csv('data/raw/reviews_raw.csv')
print(f"      Shape      : {df.shape}")
print(f"      Columns    : {df.columns.tolist()}")
print(f"      First row  : \n{df.iloc[0]}")

# ── STEP 2: Basic data quality checks ─────────────────────────
# ALWAYS check your data before doing anything else!
# This catches corrupted rows, missing values, wrong types

print("\n[2/7] Data quality check...")
print(f"      Missing values:\n{df.isnull().sum()}")
print(f"      Data types:\n{df.dtypes}")
print(f"      Duplicate rows: {df.duplicated().sum()}")

# Remove any rows where text is missing
before = len(df)
df = df.dropna(subset=['text', 'stars', 'chain'])
print(f"      Removed {before - len(df)} rows with missing values")
print(f"      Clean dataset size: {len(df):,} rows")

# Convert date to datetime type
# Why? So we can do date math like "last 30 days"
df['date'] = pd.to_datetime(df['date'])

# ── STEP 3: EDA Charts ────────────────────────────────────────
# EDA = Exploratory Data Analysis
# We LOOK at the data before feeding it to the model
# "Never trust data you haven't visualised"

print("\n[3/7] Creating EDA charts...")

# Chart 1 — Star rating distribution
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Restaurant Reviews — EDA Overview',
             fontsize=16, fontweight='bold')

# How many reviews of each star rating?
star_counts = df['stars'].value_counts().sort_index()
colors = ['#e74c3c','#e67e22','#f1c40f','#2ecc71','#27ae60']
axes[0, 0].bar(star_counts.index, star_counts.values,
               color=colors, edgecolor='black', width=0.6)
axes[0, 0].set_title('Star Rating Distribution', fontweight='bold')
axes[0, 0].set_xlabel('Stars')
axes[0, 0].set_ylabel('Number of Reviews')
for i, (star, count) in enumerate(star_counts.items()):
    axes[0, 0].text(star, count + 100, f'{count:,}',
                    ha='center', fontsize=9)

# How many reviews per chain?
chain_counts = df['chain'].value_counts()
axes[0, 1].bar(chain_counts.index, chain_counts.values,
               color='steelblue', edgecolor='black')
axes[0, 1].set_title('Reviews per Chain', fontweight='bold')
axes[0, 1].set_xlabel('Chain')
axes[0, 1].set_ylabel('Count')
axes[0, 1].tick_params(axis='x', rotation=30)

# Average rating per chain — which chain is best?
avg_ratings = df.groupby('chain')['stars'].mean().sort_values()
bar_colors  = ['#e74c3c' if r < 3.5 else '#2ecc71'
               for r in avg_ratings.values]
axes[1, 0].barh(avg_ratings.index, avg_ratings.values,
                color=bar_colors, edgecolor='black')
axes[1, 0].set_title('Average Rating per Chain', fontweight='bold')
axes[1, 0].set_xlabel('Average Stars')
axes[1, 0].axvline(x=3.5, color='gray', linestyle='--',
                    label='Good threshold (3.5)')
axes[1, 0].legend()

# Review length — how long are reviews?
df['word_count'] = df['text'].str.split().str.len()
axes[1, 1].hist(df['word_count'].clip(0, 60),
                bins=30, color='purple',
                edgecolor='black', alpha=0.7)
axes[1, 1].set_title('Review Length (words)', fontweight='bold')
axes[1, 1].set_xlabel('Word Count')
axes[1, 1].set_ylabel('Number of Reviews')
axes[1, 1].axvline(df['word_count'].mean(), color='red',
                    linestyle='--',
                    label=f"Mean: {df['word_count'].mean():.0f}")
axes[1, 1].legend()

plt.tight_layout()
plt.savefig('notebooks/01_eda_overview.png',
            dpi=150, bbox_inches='tight')
plt.close()
print("      ✅ Saved: notebooks/01_eda_overview.png")

# Chart 2 — Monthly rating trend per chain
# This shows HOW ratings changed over time
# Very important for business insights!
print("      Creating trend chart...")
df['year_month'] = df['date'].dt.to_period('M').astype(str)

monthly = (df.groupby(['year_month', 'chain'])['stars']
             .mean()
             .reset_index())

plt.figure(figsize=(14, 6))
chain_colors = {
    "McDonald's": '#e74c3c',
    'Starbucks':  '#27ae60',
    'Subway':     '#f39c12',
    'Pizza Hut':  '#8e44ad',
    'KFC':        '#2980b9',
}

for chain in df['chain'].unique():
    chain_data = monthly[monthly['chain'] == chain]
    plt.plot(
        chain_data['year_month'],
        chain_data['stars'],
        marker='o', markersize=3,
        label=chain,
        color=chain_colors.get(chain, 'gray'),
        linewidth=2
    )

plt.title('Monthly Average Rating Trend by Chain',
          fontsize=14, fontweight='bold')
plt.xlabel('Month')
plt.ylabel('Average Stars')
plt.legend()
plt.xticks(
    range(0, len(monthly['year_month'].unique()), 3),
    monthly['year_month'].unique()[::3],
    rotation=45, ha='right'
)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('notebooks/02_rating_trends.png',
            dpi=150, bbox_inches='tight')
plt.close()
print("      ✅ Saved: notebooks/02_rating_trends.png")

# Chart 3 — Word clouds for positive vs negative reviews
# Word clouds show the MOST COMMON words visually
# Bigger word = appears more often
print("      Creating word clouds...")
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

stopwords = {
    'the','a','an','and','or','but','in','on','at','to',
    'for','of','with','is','was','it','i','my','we','they',
    'this','that','have','had','be','are','were','not','so',
    'very','really','just','got','get','go','went','food',
    'restaurant','place','came','come'
}

for ax, (label, color, stars_filter, title) in zip(axes, [
    ('positive', 'YlGn',  df['stars'] >= 4, 'Positive Reviews (4-5 stars)'),
    ('negative', 'OrRd',  df['stars'] <= 2, 'Negative Reviews (1-2 stars)'),
]):
    subset = df[stars_filter]['text'].dropna()
    text   = ' '.join(subset.str.lower().values)

    wc = WordCloud(
        width=600, height=350,
        background_color='white',
        colormap=color,
        stopwords=stopwords,
        max_words=80,
        prefer_horizontal=0.9
    ).generate(text)

    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    ax.set_title(title, fontsize=13, fontweight='bold')

plt.tight_layout()
plt.savefig('notebooks/03_wordclouds.png',
            dpi=150, bbox_inches='tight')
plt.close()
print("      ✅ Saved: notebooks/03_wordclouds.png")

# ── STEP 4: Clean the review text ────────────────────────────
# Raw text is messy — has special characters, extra spaces etc.
# We clean it before feeding to the AI model

print("\n[4/7] Cleaning review text...")

def clean_text(text):
    """
    Clean raw review text step by step.

    Why do we clean text?
    The AI model works better with clean, consistent text.
    "The food was GREAT!!!" and "the food was great" 
    should mean the same thing to the model.

    Steps:
    1. Make everything lowercase
    2. Remove URLs (http://...)
    3. Keep only letters and basic punctuation
    4. Remove extra spaces
    """
    if not isinstance(text, str):
        return ""

    # Step 1: lowercase
    text = text.lower()

    # Step 2: remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)

    # Step 3: keep only letters, spaces, and basic punctuation
    text = re.sub(r'[^a-zA-Z\s!?.,]', '', text)

    # Step 4: remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text

df['clean_text'] = df['text'].apply(clean_text)

# Check a few examples
print("      Sample cleaned texts:")
for i in range(3):
    print(f"      Original : {df['text'].iloc[i][:60]}...")
    print(f"      Cleaned  : {df['clean_text'].iloc[i][:60]}...")
    print()

# ── STEP 5: Create Sentiment Labels ──────────────────────────
# Convert star ratings → sentiment categories
# This is our TARGET variable — what the AI will predict

print("\n[5/7] Creating sentiment labels...")

def stars_to_sentiment(stars):
    """
    Map star rating to 3-class sentiment label.

    Why 3 classes not 5?
    3 classes are cleaner and more useful for business:
    - Negative = unhappy customer (needs action)
    - Neutral  = okay experience (monitor)
    - Positive = happy customer (encourage more)

    1-2 stars → 0 (Negative)
    3 stars   → 1 (Neutral)
    4-5 stars → 2 (Positive)
    """
    if stars <= 2:
        return 0    # Negative
    elif stars == 3:
        return 1    # Neutral
    else:
        return 2    # Positive

df['sentiment']       = df['stars'].apply(stars_to_sentiment)
df['sentiment_label'] = df['sentiment'].map({
    0: 'Negative',
    1: 'Neutral',
    2: 'Positive'
})

print(f"      Sentiment distribution:")
print(df['sentiment_label'].value_counts().to_string())

# ── STEP 6: Aspect Extraction ─────────────────────────────────
# This is the UNIQUE part of our project!
# We detect WHICH part of the restaurant each review is about
# food? service? price? cleanliness? speed?

print("\n[6/7] Extracting aspects...")

ASPECT_KEYWORDS = {
    'food':        ['food','burger','pizza','chicken','taste',
                    'meal','dish','menu','sandwich','coffee',
                    'breakfast','lunch','dinner','fresh','stale',
                    'delicious','bland','cold','hot','drink'],
    'service':     ['service','staff','employee','worker','manager',
                    'rude','friendly','helpful','attitude','polite',
                    'cashier','waiter','server'],
    'speed':       ['wait','slow','fast','quick','minutes','long',
                    'delay','time','queue','line','speedy','rush'],
    'cleanliness': ['clean','dirty','mess','hygiene','bathroom',
                    'floor','table','trash','gross','filthy','tidy'],
    'price':       ['price','expensive','cheap','afford','value',
                    'cost','money','worth','overpriced','deal'],
    'ambiance':    ['atmosphere','noise','music','decor','seating',
                    'comfortable','crowded','parking','environment'],
}

def extract_aspects(text):
    """
    Find which restaurant aspects are mentioned in a review.

    Example:
    "The food was cold but the staff were friendly"
    → aspects: "food, service"

    This lets us say:
    "McDonald's scores 4.2 for service but 2.8 for cleanliness"
    That is MUCH more useful than just "McDonald's = 3.2 stars"!
    """
    if not isinstance(text, str):
        return 'general'

    text_lower = text.lower()
    found = [
        aspect
        for aspect, keywords in ASPECT_KEYWORDS.items()
        if any(kw in text_lower for kw in keywords)
    ]
    return ', '.join(found) if found else 'general'

df['aspects'] = df['clean_text'].apply(extract_aspects)

print(f"      Sample aspects extracted:")
for i in range(3):
    print(f"      Text   : {df['clean_text'].iloc[i][:50]}...")
    print(f"      Aspects: {df['aspects'].iloc[i]}")
    print()

# Chart 4 — Aspect analysis per chain
print("      Creating aspect analysis chart...")

aspect_list = list(ASPECT_KEYWORDS.keys())
chains      = df['chain'].unique()

fig, ax = plt.subplots(figsize=(12, 6))

x     = np.arange(len(aspect_list))
width = 0.15

for i, chain in enumerate(chains):
    chain_df = df[df['chain'] == chain]
    scores   = []
    for aspect in aspect_list:
        mask  = chain_df['aspects'].str.contains(aspect, na=False)
        score = chain_df[mask]['stars'].mean() if mask.sum() > 5 else 3.0
        scores.append(score)

    offset = (i - len(chains)/2) * width
    bars   = ax.bar(x + offset, scores, width,
                    label=chain,
                    color=list(chain_colors.values())[i],
                    alpha=0.85, edgecolor='black', linewidth=0.5)

ax.set_title('Average Rating by Aspect per Chain',
             fontsize=14, fontweight='bold')
ax.set_xlabel('Aspect')
ax.set_ylabel('Average Stars')
ax.set_xticks(x)
ax.set_xticklabels(aspect_list, rotation=15)
ax.axhline(y=3.5, color='gray', linestyle='--',
            alpha=0.7, label='Good threshold')
ax.legend(loc='upper right', fontsize=9)
ax.set_ylim(1, 5.5)
ax.grid(True, alpha=0.2, axis='y')

plt.tight_layout()
plt.savefig('notebooks/04_aspect_analysis.png',
            dpi=150, bbox_inches='tight')
plt.close()
print("      ✅ Saved: notebooks/04_aspect_analysis.png")

# ── STEP 7: Save processed data ───────────────────────────────
print("\n[7/7] Saving processed dataset...")

cols_to_save = [
    'review_id', 'chain', 'stars', 'sentiment',
    'sentiment_label', 'text', 'clean_text',
    'date', 'aspects', 'city', 'word_count'
]

df[cols_to_save].to_csv(
    'data/processed/reviews_processed.csv',
    index=False
)

print(f"      ✅ Saved: data/processed/reviews_processed.csv")
print(f"      Shape  : {df[cols_to_save].shape}")

# ── Final Summary ─────────────────────────────────────────────
print("\n" + "=" * 55)
print("PREPROCESSING COMPLETE!")
print("=" * 55)
print(f"Total reviews processed : {len(df):,}")
print(f"Sentiment breakdown     :")
print(df['sentiment_label'].value_counts().to_string())
print(f"\nCharts saved to notebooks/ folder:")
print("  01_eda_overview.png")
print("  02_rating_trends.png")
print("  03_wordclouds.png")
print("  04_aspect_analysis.png")
print("\nNext step: python train_sentiment.py")