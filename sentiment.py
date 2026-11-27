
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Trained model location
MODEL_PATH = Path(__file__).parent / "models"

# Use Mac CPU for inference
DEVICE = torch.device("cpu")

# Load model and tokenizer only on
tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))

model = AutoModelForSequenceClassification.from_pretrained(
    str(MODEL_PATH)
)

model.to(DEVICE)
model.eval()


def analyze_sentiment(text):

    if not isinstance(text, str) or not text.strip():
        return {
            "sentiment": "Neutral",
            "positive": 0.0,
            "negative": 0.0,
            "neutral": 1.0,
            "compound": 0.0
        }

    # Tokenize input
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=128,
        padding=True
    )

    inputs = {key: value.to(DEVICE) for key, value in inputs.items()}

    # Predict sentiment
    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)[0]

    scores = probabilities.cpu().tolist()

    negative = scores[0]
    neutral = scores[1]
    positive = scores[2]

    predicted_id = int(torch.argmax(probabilities).item())

    labels = {
        0: "Negative",
        1: "Neutral",
        2: "Positive"
    }

    sentiment = labels[predicted_id]

    return {
        "sentiment": sentiment,
        "positive": positive,
        "negative": negative,
        "neutral": neutral,
        "compound": positive - negative
    }
