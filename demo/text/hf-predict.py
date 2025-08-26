from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch
import string
import warnings

warnings.simplefilter("ignore", FutureWarning)
warnings.simplefilter("ignore", UserWarning)


# ── 1. Model Assets ────────────────────────────────────────────────────────────
_MODEL_PATH = "helinivan/english-sarcasm-detector"
_tokenizer = AutoTokenizer.from_pretrained(_MODEL_PATH)
_model = AutoModelForSequenceClassification.from_pretrained(_MODEL_PATH)
_model.eval()                       # inference mode
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_model.to(_device)

# ── 2. Lightweight Pre-processor ───────────────────────────────────────────────
def _clean(text: str) -> str:
    """Lower-case, drop punctuation, trim whitespace."""
    return text.lower().translate(str.maketrans("", "", string.punctuation)).strip()

# ── 3. Inference Wrapper ───────────────────────────────────────────────────────
def classify_sarcasm(text: str) -> dict:
    """
    Classify `text` as sarcastic or not.

    Returns
    -------
    dict
        {
          "is_sarcastic": "sarcastic" | "not sarcastic",
          "confidence": 0.0-1.0 (float)
        }
    """
    # Tokenize
    inputs = _tokenizer(
        [_clean(text)],
        padding=True,
        truncation=True,
        max_length=256,
        return_tensors="pt",
    ).to(_device)

    # Model forward pass
    with torch.no_grad():
        logits = _model(**inputs).logits

    # Convert to probabilities
    probs = logits.softmax(dim=-1).squeeze()
    confidence, pred_idx = torch.max(probs, dim=-1)
    label = "sarcastic" if pred_idx.item() == 1 else "not sarcastic"

    return {"is_sarcastic": label, "confidence": confidence.item()}

# ── 4. Quick Demo ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
   sample = "CIA Realizes It's Been Using Black Highlighters All These Years."
   result = classify_sarcasm(sample)
   print(f"Expected: NOT Sarcastic, Prediction: {result['is_sarcastic']}, Confidence: {result['confidence']:.4f}")

   sample = "Since it's not bee season, you can have my epinephrine."
   result = classify_sarcasm(sample)
   print(f"Expected: NOT Sarcastic, Prediction: {result['is_sarcastic']}, Confidence: {result['confidence']:.4f}")

   sample = "Lois Lane is falling, accelerating at an initial rate of 32 feet per second per second. Superman swoops down to save her by reaching out two arms of steel. Miss Lane, who is now traveling at approximately 120 miles an hour, hits them and is immediately sliced into three equal pieces."
   result = classify_sarcasm(sample)
   print(f"Expected: NOT Sarcastic, Prediction: {result['is_sarcastic']}, Confidence: {result['confidence']:.4f}")

   sample = "Technically, yes. But, if you'll notice... It's reversible!"
   result = classify_sarcasm(sample)
   print(f"Expected: NOT Sarcastic, Prediction: {result['is_sarcastic']}, Confidence: {result['confidence']:.4f}")

   sample = "You were very clear. As was everyone else at the table."
   result = classify_sarcasm(sample)
   print(f"Expected: NOT Sarcastic, Prediction: {result['is_sarcastic']}, Confidence: {result['confidence']:.4f}")

   sample = "There's no hurry. Tell them more about their secret love for each other."
   result = classify_sarcasm(sample)
   print(f"Expected: NOT Sarcastic, Prediction: {result['is_sarcastic']}, Confidence: {result['confidence']:.4f}")

   sample = "Excuse me, but what about me? Why don't I get a shot?"
   result = classify_sarcasm(sample)
   print(f"Expected: NOT Sarcastic, Prediction: {result['is_sarcastic']}, Confidence: {result['confidence']:.4f}")


   sample = "Okay, here's an idea. What if I change my name and go live with my cousin and her husband, Avi, in Israel?"
   result = classify_sarcasm(sample)
   print(f"Expected: Sarcastic, Prediction: {result['is_sarcastic']}, Confidence: {result['confidence']:.4f}")

   sample = "Ooh, big talk from a man who was once treed by a chicken."
   result = classify_sarcasm(sample)
   print(f"Expected: Sarcastic, Prediction: {result['is_sarcastic']}, Confidence: {result['confidence']:.4f}")

   sample = "Obviously, waitressing at The Cheese Cake Factory is a complex socio-economic activity that requires a great deal of analysis and planning."
   result = classify_sarcasm(sample)
   print(f"Expected: Sarcastic, Prediction: {result['is_sarcastic']}, Confidence: {result['confidence']:.4f}")

   sample = "I'm sorry, fiddling with yourself in the bathtub is a real class act."
   result = classify_sarcasm(sample)
   print(f"Expected: Sarcastic, Prediction: {result['is_sarcastic']}, Confidence: {result['confidence']:.4f}")

   sample = "I understand your point, but given a choice, Jews always go with Chinese food."
   result = classify_sarcasm(sample)
   print(f"Expected: Sarcastic, Prediction: {result['is_sarcastic']}, Confidence: {result['confidence']:.4f}")

   sample = "Can we please talk about something else? Maybe something vaguely related to life as we know it on this planet?"
   result = classify_sarcasm(sample)
   print(f"Expected: Sarcastic, Prediction: {result['is_sarcastic']}, Confidence: {result['confidence']:.4f}")
