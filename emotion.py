
from transformers import pipeline

_emotion_model = None


def load_emotion_model():
    global _emotion_model

    if _emotion_model is None:
        _emotion_model = pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            top_k=1,
            device=-1
        )

    return _emotion_model


def analyze_emotion(text, emotion_model):
    if not isinstance(text, str) or not text.strip():
        return {
            "emotion": "Unknown",
            "confidence": 0.0
        }

    result = emotion_model(
        text,
        truncation=True,
        max_length=128
    )

    if isinstance(result[0], list):
        result = result[0]

    emotion = result[0]["label"].capitalize()
    confidence = float(result[0]["score"])

    return {
        "emotion": emotion,
        "confidence": confidence
    }
