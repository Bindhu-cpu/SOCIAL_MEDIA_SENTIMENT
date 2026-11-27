
import streamlit as st
import pandas as pd
import plotly.express as px
st.markdown("""
<style>
div[data-testid="stAlert"] {
    background-color: #1e293b !important;
    border: 1px solid #64748b !important;
}

div[data-testid="stAlert"] * {
    color: #ffffff !important;
    opacity: 1 !important;
    font-weight: 700 !important;
}

div[data-testid="stAlert"] svg {
    fill: #ffffff !important;
}
</style>
""", unsafe_allow_html=True)
from PIL import Image
import pytesseract
from sentiment import analyze_sentiment
from emotion import load_emotion_model, analyze_emotion


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="SocialPulse AI",
    page_icon="📊",
    layout="wide"
)


# ---------------- CUSTOM STYLING ----------------


# ---------------- PREMIUM UI STYLING ----------------

st.markdown("""
<style>

/* Main application */
.stApp {
    background: linear-gradient(135deg, #0B1120, #111827);
    color: #F8FAFC;
}

/* Main content */
.block-container {
    padding: 2.5rem 3rem;
    max-width: 1450px;
}

/* All text visibility */
.stApp,
.stApp p,
.stApp span,
.stApp label,
.stApp li,
.stMarkdown,
.stText,
[data-testid="stMetricLabel"],
[data-testid="stMetricValue"],
[data-testid="stMetricDelta"] {
    color: #E2E8F0 !important;
}

/* Main headings */
h1, h2, h3, h4 {
    color: #F8FAFC !important;
    font-weight: 700 !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #111827 !important;
    border-right: 1px solid #263449;
}

[data-testid="stSidebar"] * {
    color: #E2E8F0 !important;
}

/* Metric cards */
[data-testid="stMetric"] {
    background: #1E293B;
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 22px;
    box-shadow: 0 4px 15px rgba(0,0,0,0.15);
}

[data-testid="stMetricLabel"] {
    color: #CBD5E1 !important;
}

[data-testid="stMetricValue"] {
    color: #FFFFFF !important;
    font-size: 2rem !important;
    font-weight: 700 !important;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(90deg, #6366F1, #8B5CF6);
    color: white !important;
    border: none;
    border-radius: 9px;
    padding: 0.65rem 1.2rem;
    font-weight: 600;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #4F46E5;
    border: none;
    color: white !important;
}

/* Text areas and inputs */
.stTextArea textarea,
.stTextInput input {
    background: #1E293B !important;
    color: #FFFFFF !important;
    border: 1px solid #475569 !important;
    border-radius: 9px;
}

.stTextArea textarea::placeholder {
    color: #94A3B8 !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: #1E293B;
    border: 1px dashed #64748B;
    border-radius: 12px;
    padding: 15px;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid #334155;
    border-radius: 10px;
}

/* Dividers */
hr {
    border-color: #334155 !important;
}

/* Streamlit top header */
[data-testid="stHeader"] {
    background: rgba(11,17,32,0.95);
}

/* Captions */
.stCaption,
[data-testid="stCaptionContainer"] {
    color: #94A3B8 !important;
}

</style>
""", unsafe_allow_html=True)

# ---------------- MODEL LOADING ----------------

@st.cache_resource
def get_emotion_model():
    return load_emotion_model()


# ---------------- FUNCTIONS ----------------

def get_sentiment_result(text):
    return analyze_sentiment(text)


def get_comment_emotion(text, emotion_model):
    return analyze_emotion(text, emotion_model)
def analyze_post(post, emotion_model):
    sentiment = analyze_sentiment(post)
    emotion = analyze_emotion(post, emotion_model)

    return {
        "Sentiment": sentiment["sentiment"],
        "Emotion": emotion["emotion"],
        "Confidence": emotion["confidence"],
        "Positive Score": sentiment["positive"],
        "Negative Score": sentiment["negative"],
        "Neutral Score": sentiment["neutral"]
    }


def sentiment_chart(df):
    counts = df["Sentiment"].value_counts().reset_index()
    counts.columns = ["Sentiment", "Count"]

    fig = px.pie(
        counts,
        names="Sentiment",
        values="Count",
        hole=0.5,
        title="Sentiment Distribution",
        color="Sentiment",
        color_discrete_map={
            "Positive": "#22c55e",
            "Negative": "#ef4444",
            "Neutral": "#64748b"
        }
    )

    fig.update_layout(
        paper_bgcolor="#111827",
        plot_bgcolor="#111827",
        font_color="white"
    )

    return fig


# ---------------- HEADER ----------------

st.title("📊 SocialPulse AI")
st.caption(
    "AI-powered Social Media Sentiment & Emotion Analysis"
)

st.markdown("---")


# ---------------- SIDEBAR ----------------

st.sidebar.title("SocialPulse AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Analyze Post",
        "Upload CSV"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Powered by Transformer-based NLP models"
)


# ---------------- DASHBOARD ----------------

if page == "Dashboard":

    st.header("Dashboard Overview")

    try:
        data = pd.read_csv("sample_posts.csv")

        if "post_text" in data.columns:
            posts = data["post_text"].dropna().astype(str)

        elif "text" in data.columns:
            posts = data["text"].dropna().astype(str)

        else:
            st.warning(
                "sample_posts.csv must contain post_text or text column."
            )
            st.stop()

        if posts.empty:
            st.info("No sample posts available.")
            st.stop()

        with st.spinner("Analyzing sample posts..."):
            results = [
                get_sentiment_result(post)
                for post in posts
            ]

        df = pd.DataFrame([
            {
                "Post": post,
                "Sentiment": result["sentiment"],
                "Positive": result["positive"],
                "Negative": result["negative"],
                "Neutral": result["neutral"]
            }
            for post, result in zip(posts, results)
        ])

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Posts", len(df))
        col2.metric(
            "Positive",
            int((df["Sentiment"] == "Positive").sum())
        )
        col3.metric(
            "Negative",
            int((df["Sentiment"] == "Negative").sum())
        )
        col4.metric(
            "Neutral",
            int((df["Sentiment"] == "Neutral").sum())
        )

        st.markdown("---")

        st.subheader("Sentiment Distribution")

        st.plotly_chart(
            sentiment_chart(df),
            use_container_width=True
        )

        st.subheader("Analyzed Posts")

        st.dataframe(df, use_container_width=True)

    except FileNotFoundError:
        st.warning("sample_posts.csv was not found.")

    except Exception as e:
        st.error(f"Dashboard error: {e}")


# ---------------- ANALYZE POST ----------------


# Analyze individual posts
elif page == "Analyze Post":

    st.header("🔍 Analyze Social Media Post")
    st.write("Choose how you want to provide your post.")

    input_method = st.radio(
        "Select input method",
        ["Post URL", "Post Text", "Post Image"],
        horizontal=True
    )

    post = ""

    if input_method == "Post URL":
        post_url = st.text_input(
            "Paste Instagram / Facebook / X post URL",
            placeholder="https://..."
        )

        st.info(
            "Automatic extraction may not work for every social "
            "media link because of platform restrictions."
        )

        post = st.text_area(
            "Paste the post text here",
            placeholder="Paste the caption or post content..."
        )

        if post_url:
            st.caption(f"Post URL: {post_url}")

    elif input_method == "Post Text":
        post = st.text_area(
            "Enter your post text",
            placeholder="Write or paste your social media post..."
        )

    elif input_method == "Post Image":
        uploaded_image = st.file_uploader(
            "Upload post screenshot",
            type=["png", "jpg", "jpeg"]
        )

        if uploaded_image:
            image = Image.open(uploaded_image)
            st.image(image, caption="Uploaded Post", use_container_width=True)

            if st.button("Extract Text from Image"):
                extracted_text = pytesseract.image_to_string(image)
                st.session_state["extracted_post"] = extracted_text

        post = st.text_area(
            "Extracted Text (you can edit this)",
            value=st.session_state.get("extracted_post", ""),
            key="image_post_text"
        )

    st.markdown("---")
    if st.button("🚀 Analyze Post", use_container_width=True):

        if post.strip():

            with st.spinner("Analyzing post..."):
                emotion_model = get_emotion_model()
                result = analyze_post(post, emotion_model)

            st.markdown("""
<div style="
    background-color: #dcfce7;
    color: #166534;
    padding: 16px;
    border-radius: 10px;
    font-weight: bold;
    font-size: 16px;">
    Analysis completed!
</div>
""", unsafe_allow_html=True)

            col1, col2 = st.columns(2)

            col1.metric("Sentiment", result["Sentiment"])
            col2.metric("Detected Emotion", result["Emotion"])

            st.metric(
                "Emotion Confidence",
                f'{result["Confidence"] * 100:.2f}%'
            )

            st.subheader("Sentiment Scores")

            st.json({
                "Positive": result["Positive Score"],
                "Negative": result["Negative Score"],
                "Neutral": result["Neutral Score"]
            })

        else:
            st.warning("Please provide post text before analyzing.")
    
            st.warning("Please provide post text before analyzing.")

# ---------------- CSV UPLOAD ----------------

elif page == "Upload CSV":

    st.header("Upload Social Media Dataset")

    st.write(
        "Upload a CSV containing a post_text or text column. "
        "An optional comments column can contain one comment per row."
    )

    uploaded_file = st.file_uploader(
        "Choose CSV file",
        type=["csv"]
    )

    if uploaded_file:

        try:
            data = pd.read_csv(uploaded_file)

            if "post_text" in data.columns:
                post_column = "post_text"

            elif "text" in data.columns:
                post_column = "text"

            else:
                st.error(
                    "CSV needs a post_text or text column."
                )
                st.stop()

            posts = data[post_column].dropna().astype(str)

            if posts.empty:
                st.warning("No posts found.")
                st.stop()

            with st.spinner("Analyzing uploaded posts..."):

                rows = []

                for post in posts:
                    result = get_sentiment_result(post)

                    rows.append({
                        "Post": post,
                        "Sentiment": result["sentiment"],
                        "Positive": result["positive"],
                        "Negative": result["negative"],
                        "Neutral": result["neutral"]
                    })

            result_df = pd.DataFrame(rows)

            st.markdown("""
<div style="
    background-color: #dcfce7;
    color: #166534;
    padding: 16px;
    border-radius: 10px;
    font-weight: bold;
    font-size: 16px;">
    Post analysis completed!
</div>
""", unsafe_allow_html=True)

            st.metric("Total Posts Analyzed", len(result_df))

            st.plotly_chart(
                sentiment_chart(result_df),
                use_container_width=True
            )

            st.dataframe(
                result_df,
                use_container_width=True
            )

            # Optional comments column

            if "comments" in data.columns:

                st.markdown("---")
                st.subheader("Comment Emotion Analysis")

                comments = (
                    data["comments"]
                    .dropna()
                    .astype(str)
                )

                if not comments.empty:

                    with st.spinner("Analyzing comment emotions..."):
                        emotion_model = get_emotion_model()

                        emotion_rows = []

                        for comment in comments:
                            result = get_comment_emotion(
                                comment,
                                emotion_model
                            )

                            emotion_rows.append({
                                "Comment": comment,
                                "Emotion": result["emotion"],
                                "Confidence": result["confidence"]
                            })

                    emotion_df = pd.DataFrame(emotion_rows)

                    st.dataframe(
                        emotion_df,
                        use_container_width=True
                    )

                    emotion_counts = (
                        emotion_df["Emotion"]
                        .value_counts()
                        .reset_index()
                    )

                    emotion_counts.columns = ["Emotion", "Count"]

                    fig = px.bar(
                        emotion_counts,
                        x="Emotion",
                        y="Count",
                        title="Comment Emotion Distribution"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

            csv = result_df.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Post Analysis",
                csv,
                "socialpulse_post_analysis.csv",
                "text/csv"
            )

        except Exception as e:
            st.error(f"CSV analysis error: {e}")


# ---------------- FOOTER ----------------

st.markdown("---")

st.caption(
    "SocialPulse AI | Sentiment & Emotion Intelligence"
)
