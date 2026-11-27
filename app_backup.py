
import streamlit as st
import pandas as pd
import plotly.express as px

from sentiment import analyze_sentiment
from emotion import load_emotion_model, analyze_emotion


# Page configuration
st.set_page_config(
    page_title="Social Media Sentiment Analysis",
    page_icon="📊",
    layout="wide"
)

# Custom title
st.title("📊 Social Media Sentiment Analysis")
st.write(
    "An NLP-based application to analyze sentiments "
    "and emotions expressed in social media posts."
)

st.markdown("---")


# Load emotion detection model
@st.cache_resource
def get_emotion_model():
    return load_emotion_model()


# Analyze one post
def analyze_post(post, emotion_model):
    sentiment_result = analyze_sentiment(post)
    emotion_result = analyze_emotion(post, emotion_model)

    return {
        "Post": post,
        "Sentiment": sentiment_result["sentiment"],
        "Emotion": emotion_result["emotion"],
        "Confidence": round(emotion_result["confidence"], 3),
        "Positive Score": sentiment_result["positive"],
        "Negative Score": sentiment_result["negative"],
        "Neutral Score": sentiment_result["neutral"]
    }


# Sidebar
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Choose a page",
    ["Dashboard", "Analyze Posts", "Upload CSV"]
)

st.sidebar.info(
    "This project uses NLP techniques, VADER "
    "and a pretrained Transformer model."
)


# Load model when needed
if page in ["Dashboard", "Analyze Posts", "Upload CSV"]:
    with st.spinner("Loading NLP emotion detection model..."):
        emotion_model = get_emotion_model()


# Dashboard page
if page == "Dashboard":

    st.header("📈 Dashboard Overview")

    try:
        data = pd.read_csv("sample_posts.csv")

        results = [
            analyze_post(post, emotion_model)
            for post in data["post_text"].dropna()
        ]

        df = pd.DataFrame(results)

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Posts", len(df))
        col2.metric(
            "Positive Posts",
            int((df["Sentiment"] == "Positive").sum())
        )
        col3.metric(
            "Negative Posts",
            int((df["Sentiment"] == "Negative").sum())
        )

        st.subheader("Sentiment Distribution")

        sentiment_counts = df["Sentiment"].value_counts().reset_index()
        sentiment_counts.columns = ["Sentiment", "Count"]

        fig1 = px.pie(
            sentiment_counts,
            names="Sentiment",
            values="Count",
            title="Sentiment Distribution",
            hole=0.4
        )

        st.plotly_chart(fig1, use_container_width=True)

        st.subheader("Emotion Distribution")

        emotion_counts = df["Emotion"].value_counts().reset_index()
        emotion_counts.columns = ["Emotion", "Count"]

        fig2 = px.bar(
            emotion_counts,
            x="Emotion",
            y="Count",
            title="Emotion Analysis"
        )

        st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Analyzed Posts")
        st.dataframe(df, use_container_width=True)

    except Exception as e:
        st.error(f"Dashboard error: {e}")


# Analyze individual posts
elif page == "Analyze Posts":

    st.header("✍️ Analyze a Social Media Post")

    post = st.text_area(
        "Enter your social media post:",
        placeholder="Write something here..."
    )

    if st.button("Analyze Post"):

        if post.strip():

            with st.spinner("Analyzing your post using NLP..."):

                result = analyze_post(post, emotion_model)

            st.success("Analysis completed!")

            col1, col2 = st.columns(2)

            col1.metric("Sentiment", result["Sentiment"])
            col2.metric("Detected Emotion", result["Emotion"])

            st.write(
                "Emotion Confidence:",
                f'{result["Confidence"] * 100:.2f}%'
            )

            st.subheader("Sentiment Scores")

            st.json({
                "Positive": result["Positive Score"],
                "Negative": result["Negative Score"],
                "Neutral": result["Neutral Score"]
            })

        else:
            st.warning("Please enter a social media post.")


# Upload CSV page
elif page == "Upload CSV":

    st.header("📂 Upload Social Media Dataset")

    st.write(
        "Upload a CSV file containing a column named "
        "'post_text' or 'text'."
    )

    uploaded_file = st.file_uploader(
        "Choose CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        data = pd.read_csv(uploaded_file)

        if "post_text" in data.columns:
            post_column = "post_text"
        elif "text" in data.columns:
            post_column = "text"
        else:
            st.error(
                "CSV must contain a 'post_text' or 'text' column."
            )
            st.stop()

        posts = data[post_column].dropna().astype(str)

        if posts.empty:
            st.warning("No posts found in the uploaded dataset.")
        else:
            with st.spinner("Analyzing uploaded posts using NLP..."):

                results = [
                    analyze_post(post, emotion_model)
                    for post in posts
                ]

            df = pd.DataFrame(results)

            st.success("Dataset analysis completed!")

            st.subheader("Analysis Results")
            st.dataframe(df, use_container_width=True)

            st.subheader("Sentiment Distribution")

            counts = df["Sentiment"].value_counts().reset_index()
            counts.columns = ["Sentiment", "Count"]

            fig = px.bar(
                counts,
                x="Sentiment",
                y="Count",
                title="Sentiment Analysis Results"
            )

            st.plotly_chart(fig, use_container_width=True)

            csv = df.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Analysis Results",
                data=csv,
                file_name="sentiment_analysis_results.csv",
                mime="text/csv"
            )


st.markdown("---")
st.caption("Developed using Python, NLP, Streamlit and Machine Learning.")
