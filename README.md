# 🍔 Restaurant AI Intelligence Platform

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://python.org)
[![Flask](https://img.shields.io/badge/Flask-3.0-black?logo=flask)](https://flask.palletsprojects.com)
[![ML](https://img.shields.io/badge/ML-99.48%25_Accuracy-green)](https://scikit-learn.org)
[![NLP](https://img.shields.io/badge/NLP-Sentiment_Analysis-orange)](https://scikit-learn.org)

> An end-to-end AI-powered business intelligence platform that analyses
> restaurant reviews using NLP and Machine Learning to generate competitor
> insights, detect rating anomalies, and provide real-time sentiment analysis.

## 🚀 Live Demo
[👉 View Live Dashboard](#)

## 📊 Dashboard Features
- KPI Cards — Total reviews, avg rating, top performer, active alerts
- Rating Trend Chart — Monthly performance per chain (3 years)
- Sentiment Distribution — Positive/Neutral/Negative breakdown
- Aspect Radar Chart — Food vs Service vs Speed vs Cleanliness vs Price
- Competitor Intelligence Table — Revenue impact, 30-day trend
- Anomaly Alerts — Z-score based rating drop detection
- Live Predictor — Type any review, get instant AI analysis

## 🧠 ML Pipeline
1. Data Generation — 50,000 reviews across 5 chains
2. EDA — Class distribution, word clouds, temporal trends
3. NLP Preprocessing — Text cleaning, aspect extraction
4. Sentiment Modelling — TF-IDF + Logistic Regression (99.48% accuracy)
5. Business Intelligence — Revenue impact scoring, anomaly detection
6. Flask Dashboard — 8 REST API endpoints + Chart.js visualisations

## 🛠️ Tech Stack
| Layer | Technology |
|-------|-----------|
| NLP Model | TF-IDF + Logistic Regression |
| Baseline | VADER Sentiment (78% to 99.48%) |
| Backend | Flask REST API |
| Frontend | Chart.js + Vanilla JS |
| BI Layer | Scipy Z-score anomaly detection |
| Data | Pandas, NumPy, scikit-learn |

## 📁 Project Structure
```
restaurant-ai-platform/
├── scraper.py
├── preprocess.py
├── train_sentiment.py
├── business_insights.py
├── app.py
├── templates/dashboard.html
└── requirements.txt
```

## Run Locally
```bash
git clone https://github.com/tharunreddy1922/restaurant-ai-platform
cd restaurant-ai-platform
conda create -n restaurant_ai python=3.10 -y
conda activate restaurant_ai
pip install -r requirements.txt
python scraper.py
python preprocess.py
python train_sentiment.py
python business_insights.py
python app.py
```
Open http://localhost:5000

## 📈 Results
- VADER baseline: 78.00%
- Our model: 99.48% (+21.48% improvement)
- Anomalies detected: 350
- Reviews analysed: 50,000