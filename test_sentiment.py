
from sentiment import analyze_sentiment

tests = [
    "This product is amazing!",
    "Ee movie chala bagundhi",
    "Ee movie assalu bagaledu",
    "The event is happening tomorrow"
]

for text in tests:
    result = analyze_sentiment(text)

    print("\nText:", text)
    print("Sentiment:", result["sentiment"])
    print("Positive:", round(result["positive"], 3))
    print("Negative:", round(result["negative"], 3))
    print("Neutral:", round(result["neutral"], 3))
