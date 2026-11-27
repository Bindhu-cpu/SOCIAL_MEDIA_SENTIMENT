# Social Media Sentiment Analysis

## Project Overview
Social Media Sentiment Analysis is a Python-based application that analyzes social media posts and identifies the sentiment and emotion expressed in the text.

## Objectives
- Identify Positive, Negative, and Neutral sentiments.
- Detect emotions such as Joy, Sadness, Anger, Fear, Surprise, Disgust, and Neutral.
- Visualize sentiment and emotion distribution.
- Analyze individual posts and uploaded CSV datasets.

## Technologies Used
- Python
- Streamlit
- Pandas
- Plotly
- VADER Sentiment
- Hugging Face Transformers
- PyTorch

## Features
- Analyze individual social media posts.
- Upload CSV files for bulk analysis.
- Display sentiment and emotion results.
- Interactive charts and visualizations.
- Download analyzed results as CSV.

## Installation

Install the required libraries:

pip install -r requirements.txt

## Run the Application

streamlit run app.py

## Dataset
The project includes a sample dataset named sample_posts.csv.

## Limitations
- The application analyzes text provided by the user.
- It does not directly collect posts from social media platforms.
- Sarcasm and complex slang may affect prediction accuracy.
- The emotion model is designed for English text.