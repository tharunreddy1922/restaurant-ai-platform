# ============================================================
# app.py — Flask Web Application
# ============================================================
# Flask is a web framework — it turns Python into a website.
#
# How it works:
# 1. You run "python app.py"
# 2. Flask starts a web server on your computer
# 3. You open browser at http://localhost:5000
# 4. Flask sends HTML/data to your browser
# 5. Browser shows the dashboard
#
# Routes = URLs in your app
# @app.route('/') → homepage
# @app.route('/api/data') → returns JSON data for charts
# ============================================================

from flask import Flask, render_template, jsonify, request
import pandas as pd
import numpy as np
import pickle
import json
import os
import warnings
warnings.filterwarnings('ignore')

# ── Create Flask app ──────────────────────────────────────────
app = Flask(__name__)

# ── Load everything ONCE when app starts ──────────────────────
# We load data and models here so every request is fast
# Imagine a restaurant — you prep ingredients before service
# not when each customer orders!

print("Loading data...")
df = pd.read_csv('data/processed/reviews_with_predictions.csv')
df['date'] = pd.to_datetime(df['date'])

print("Loading models...")
tfidf = pickle.load(open('models/tfidf_vectorizer.pkl', 'rb'))
model = pickle.load(open('models/sentiment_model.pkl',  'rb'))

print("Loading insights report...")
with open('data/processed/insights_report.json') as f:
    report = json.load(f)

with open('models/class_info.json') as f:
    class_info = json.load(f)

print("✅ All data loaded! Starting server...")

# ── Color scheme for charts ───────────────────────────────────
CHAIN_COLORS = {
    "McDonald's": '#e74c3c',
    'Starbucks':  '#27ae60',
    'Subway':     '#f39c12',
    'Pizza Hut':  '#8e44ad',
    'KFC':        '#2980b9',
}

SENTIMENT_COLORS = {
    'Positive': '#2ecc71',
    'Neutral':  '#f39c12',
    'Negative': '#e74c3c',
}

# ============================================================
# ROUTES — Each route is one URL in the app
# ============================================================

# ── Homepage ──────────────────────────────────────────────────
@app.route('/')
def dashboard():
    """
    Main dashboard page.
    render_template looks for dashboard.html in templates/ folder
    """
    return render_template('dashboard.html')

# ── API: Overview KPIs ────────────────────────────────────────
@app.route('/api/overview')
def api_overview():
    """
    Returns the 5 KPI numbers shown at the top of dashboard.
    KPI = Key Performance Indicator
    """
    summary = report['summary']

    return jsonify({
        'total_reviews':   f"{report['total_reviews']:,}",
        'avg_rating':      round(df['stars'].mean(), 2),
        'chains':          df['chain'].nunique(),
        'top_performer':   summary['top_performer'],
        'total_alerts':    summary['total_alerts'],
        'model_accuracy':  f"{class_info['accuracy']*100:.1f}%",
    })

# ── API: Rating Trend Chart ───────────────────────────────────
@app.route('/api/rating_trend')
def api_rating_trend():
    """
    Monthly average rating per chain.
    Returns data formatted for Chart.js line chart.
    """
    df['year_month'] = df['date'].dt.to_period('M').astype(str)

    monthly = (
        df.groupby(['year_month', 'chain'])['stars']
        .mean()
        .reset_index()
    )

    # Get sorted unique months
    months = sorted(monthly['year_month'].unique())

    # Build one dataset per chain for Chart.js
    datasets = []
    for chain in df['chain'].unique():
        chain_data = monthly[monthly['chain'] == chain]
        chain_data = chain_data.set_index('year_month')

        # Fill missing months with None
        values = [
            round(float(chain_data.loc[m, 'stars']), 2)
            if m in chain_data.index else None
            for m in months
        ]

        datasets.append({
            'label':           chain,
            'data':            values,
            'borderColor':     CHAIN_COLORS.get(chain, '#888'),
            'backgroundColor': CHAIN_COLORS.get(chain, '#888'),
            'fill':            False,
            'tension':         0.3,
            'pointRadius':     2,
        })

    return jsonify({'labels': months, 'datasets': datasets})

# ── API: Sentiment Breakdown ──────────────────────────────────
@app.route('/api/sentiment_breakdown')
def api_sentiment_breakdown():
    """
    Percentage of Positive/Neutral/Negative per chain.
    Returns data for stacked bar chart.
    """
    result = {}

    for chain in df['chain'].unique():
        chain_df = df[df['chain'] == chain]
        total    = len(chain_df)
        counts   = chain_df['predicted_label'].value_counts()

        result[chain] = {
            'Positive': round(counts.get('Positive', 0) / total * 100, 1),
            'Neutral':  round(counts.get('Neutral',  0) / total * 100, 1),
            'Negative': round(counts.get('Negative', 0) / total * 100, 1),
        }

    chains     = list(result.keys())
    sentiments = ['Positive', 'Neutral', 'Negative']

    datasets = []
    for sentiment in sentiments:
        datasets.append({
            'label':           sentiment,
            'data':            [result[c][sentiment] for c in chains],
            'backgroundColor': SENTIMENT_COLORS[sentiment],
        })

    return jsonify({'labels': chains, 'datasets': datasets})

# ── API: Aspect Radar ─────────────────────────────────────────
@app.route('/api/aspect_radar')
def api_aspect_radar():
    """
    Average rating per aspect per chain.
    Returns data for radar chart.
    """
    aspects = ['food', 'service', 'speed',
               'cleanliness', 'price', 'ambiance']
    result  = {}

    for chain in df['chain'].unique():
        chain_df = df[df['chain'] == chain]
        scores   = []

        for aspect in aspects:
            mask  = chain_df['aspects'].str.contains(
                aspect, na=False
            )
            score = float(chain_df[mask]['stars'].mean()) \
                    if mask.sum() > 5 else 3.0
            scores.append(round(score, 2))

        result[chain] = scores

    datasets = []
    for chain, scores in result.items():
        datasets.append({
            'label':           chain,
            'data':            scores,
            'borderColor':     CHAIN_COLORS.get(chain, '#888'),
            'backgroundColor': CHAIN_COLORS.get(chain, '#888') + '33',
            'pointBackgroundColor': CHAIN_COLORS.get(chain, '#888'),
        })

    return jsonify({'labels': aspects, 'datasets': datasets})

# ── API: Competitor Table ─────────────────────────────────────
@app.route('/api/competitor_table')
def api_competitor_table():
    """
    Full competitor intelligence table data.
    """
    rows = []
    for chain, data in report['competitor_data'].items():
        trend   = data['rating_trend']
        revenue = data['revenue_impact']

        rows.append({
            'chain':          chain,
            'avg_rating':     data['avg_rating'],
            'trend':          f"{trend:+.3f}",
            'trend_value':    trend,
            'revenue_impact': f"{revenue:+.2f}%",
            'revenue_value':  revenue,
            'total_reviews':  f"{data['total_reviews']:,}",
            'pct_positive':   f"{data['pct_positive']:.1f}%",
            'pct_negative':   f"{data['pct_negative']:.1f}%",
            'status':         '📈 Improving' if trend > 0 else '📉 Declining',
        })

    # Sort by avg rating descending
    rows.sort(key=lambda x: x['avg_rating'], reverse=True)
    return jsonify(rows)

# ── API: Anomaly Alerts ───────────────────────────────────────
@app.route('/api/anomalies')
def api_anomalies():
    """
    Return top 10 most severe anomaly alerts.
    """
    anomalies = report.get('anomalies', [])

    # Sort by severity then z_score
    anomalies.sort(
        key=lambda x: (
            0 if x['severity'] == 'High' else 1,
            -x['z_score']
        )
    )

    return jsonify(anomalies[:10])

# ── API: Live Predict ─────────────────────────────────────────
@app.route('/api/predict', methods=['POST'])
def api_predict():
    """
    Predict sentiment for a new review in real time.

    Accepts: {"text": "The food was amazing!"}
    Returns: {"label": "Positive", "confidence": 0.96,
               "scores": {...}}
    """
    data = request.get_json()
    text = data.get('text', '').strip()

    if not text:
        return jsonify({'error': 'No text provided'}), 400

    # Vectorize and predict
    vec    = tfidf.transform([text])
    pred   = int(model.predict(vec)[0])
    proba  = model.predict_proba(vec)[0]

    labels = ['Negative', 'Neutral', 'Positive']
    label  = labels[pred]
    conf   = float(proba[pred])

    return jsonify({
        'label':      label,
        'confidence': round(conf, 4),
        'scores': {
            'Negative': round(float(proba[0]), 4),
            'Neutral':  round(float(proba[1]), 4),
            'Positive': round(float(proba[2]), 4),
        }
    })

# ── API: Top Keywords ─────────────────────────────────────────
@app.route('/api/keywords/<chain>')
def api_keywords(chain):
    """
    Return top 15 keywords for a specific chain.
    Used for the word frequency bar chart.
    """
    chain_df = df[df['chain'] == chain]['clean_text'].dropna()
    words    = ' '.join(chain_df).split()

    stopwords = {
        'the','a','an','and','or','but','in','on','at','to',
        'for','of','with','is','was','it','i','my','we','they',
        'this','that','have','had','be','are','were','not',
        'food','restaurant','place','came','really','just','very'
    }

    freq = {}
    for w in words:
        if w not in stopwords and len(w) > 3:
            freq[w] = freq.get(w, 0) + 1

    top = sorted(freq.items(), key=lambda x: x[1], reverse=True)[:15]
    return jsonify([{'word': w, 'count': c} for w, c in top])

# ── API: City Breakdown ───────────────────────────────────────
@app.route('/api/cities')
def api_cities():
    """Average rating per city"""
    city_ratings = (
        df.groupby('city')['stars']
        .agg(['mean', 'count'])
        .reset_index()
    )
    city_ratings.columns = ['city', 'avg_rating', 'review_count']
    city_ratings = city_ratings.sort_values(
        'avg_rating', ascending=False
    )

    return jsonify(city_ratings.to_dict(orient='records'))

# ── Run the app ───────────────────────────────────────────────
if __name__ == '__main__':
    print("\n" + "="*50)
    print("🍔 Restaurant AI Platform")
    print("="*50)
    print("Open your browser at: http://localhost:5000")
    print("Press Ctrl+C to stop the server")
    print("="*50 + "\n")

    app.run(
        debug=True,
        host='0.0.0.0',
        port=5000
    )