import os
import string
from typing import Dict, Tuple
import warnings

import torch
from transformers import BertTokenizer, BertForSequenceClassification

warnings.simplefilter("ignore", FutureWarning)
warnings.simplefilter("ignore", UserWarning)

# -----------------------------
# Paths & Configuration
# -----------------------------
BASE_MODEL_NAME: str = "bert-base-uncased"  # same base used during training
CHECKPOINT_PATH: str = os.path.join(
    os.getcwd(), "results", "sarcasm_bert_en", "best_model", "model_state_dict.pth"
)

DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# Utilities
# -----------------------------

def preprocess(text: str) -> str:
    """Lower-case, remove punctuation, and trim whitespace."""
    return text.lower().translate(str.maketrans("", "", string.punctuation)).strip()


def load_model_and_tokenizer() -> Tuple[BertForSequenceClassification, BertTokenizer]:
    """Instantiate architecture and load fine-tuned weights from checkpoint."""
    tokenizer = BertTokenizer.from_pretrained(BASE_MODEL_NAME)
    model = BertForSequenceClassification.from_pretrained(BASE_MODEL_NAME, num_labels=2)
    state_dict = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model, tokenizer


def predict(text: str, model: BertForSequenceClassification, tokenizer: BertTokenizer) -> Dict[str, float]:
    """Return label (0-non-sarcastic, 1-sarcastic) and confidence score."""
    processed = preprocess(text)
    encoded = tokenizer(
        [processed],
        padding=True,
        truncation=True,
        max_length=64,
        return_tensors="pt",
    ).to(DEVICE)

    with torch.no_grad():
        logits = model(**encoded).logits
        probs = torch.softmax(logits, dim=-1).squeeze().tolist()

    confidence = max(probs)
    prediction = int(probs.index(confidence))  # 0=non-sarcastic, 1=sarcastic
    return {"is_sarcastic": prediction, "confidence": confidence}


if __name__ == "__main__":
    mdl, tok = load_model_and_tokenizer()

    sample_text = "CIA Realizes It's Been Using Black Highlighters All These Years."
    result = predict(sample_text, mdl, tok)
    label_str = "Sarcastic" if result["is_sarcastic"] else "Not Sarcastic"
    print(f"Prediction: {label_str} (confidence: {result['confidence']:.3f})")

    sample_text = "Since it's not bee season, you can have my epinephrine."
    result = predict(sample_text, mdl, tok)
    label_str = "Sarcastic" if result["is_sarcastic"] else "Not Sarcastic"
    print(f"Expected: NOT Sarcastic, Prediction: {label_str} (confidence: {result['confidence']:.3f})")

    sample_text = "Lois Lane is falling, accelerating at an initial rate of 32 feet per second per second. Superman swoops down to save her by reaching out two arms of steel. Miss Lane, who is now traveling at approximately 120 miles an hour, hits them and is immediately sliced into three equal pieces."
    result = predict(sample_text, mdl, tok)
    label_str = "Sarcastic" if result["is_sarcastic"] else "Not Sarcastic"
    print(f"Expected: NOT Sarcastic, Prediction: {label_str} (confidence: {result['confidence']:.3f})")

    sample_text = "Technically, yes. But, if you'll notice... It's reversible!"
    result = predict(sample_text, mdl, tok)
    label_str = "Sarcastic" if result["is_sarcastic"] else "Not Sarcastic"
    print(f"Expected: NOT Sarcastic, Prediction: {label_str} (confidence: {result['confidence']:.3f})")

    sample_text = "You were very clear. As was everyone else at the table."
    result = predict(sample_text, mdl, tok)
    label_str = "Sarcastic" if result["is_sarcastic"] else "Not Sarcastic"
    print(f"Expected: NOT Sarcastic, Prediction: {label_str} (confidence: {result['confidence']:.3f})")

    sample_text = "There's no hurry. Tell them more about their secret love for each other."
    result = predict(sample_text, mdl, tok)
    label_str = "Sarcastic" if result["is_sarcastic"] else "Not Sarcastic"
    print(f"Expected: NOT Sarcastic, Prediction: {label_str} (confidence: {result['confidence']:.3f})")

    sample_text = "Excuse me, but what about me? Why don't I get a shot?"
    result = predict(sample_text, mdl, tok)
    label_str = "Sarcastic" if result["is_sarcastic"] else "Not Sarcastic"
    print(f"Expected: NOT Sarcastic, Prediction: {label_str} (confidence: {result['confidence']:.3f})")


    sample_text = "Okay, here's an idea. What if I change my name and go live with my cousin and her husband, Avi, in Israel?"
    result = predict(sample_text, mdl, tok)
    label_str = "Sarcastic" if result["is_sarcastic"] else "Not Sarcastic"
    print(f"Expected: Sarcastic, Prediction: {label_str} (confidence: {result['confidence']:.3f})")

    sample_text = "Ooh, big talk from a man who was once treed by a chicken."
    result = predict(sample_text, mdl, tok)
    label_str = "Sarcastic" if result["is_sarcastic"] else "Not Sarcastic"
    print(f"Expected: Sarcastic, Prediction: {label_str} (confidence: {result['confidence']:.3f})")

    sample_text = "Obviously, waitressing at The Cheese Cake Factory is a complex socio-economic activity that requires a great deal of analysis and planning."
    result = predict(sample_text, mdl, tok)
    label_str = "Sarcastic" if result["is_sarcastic"] else "Not Sarcastic"
    print(f"Expected: Sarcastic, Prediction: {label_str} (confidence: {result['confidence']:.3f})")

    sample_text = "I'm sorry, fiddling with yourself in the bathtub is a real class act."
    result = predict(sample_text, mdl, tok)
    label_str = "Sarcastic" if result["is_sarcastic"] else "Not Sarcastic"
    print(f"Expected: Sarcastic, Prediction: {label_str} (confidence: {result['confidence']:.3f})")

    sample_text = "I understand your point, but given a choice, Jews always go with Chinese food."
    result = predict(sample_text, mdl, tok)
    label_str = "Sarcastic" if result["is_sarcastic"] else "Not Sarcastic"
    print(f"Expected: Sarcastic, Prediction: {label_str} (confidence: {result['confidence']:.3f})")

    sample_text = "Can we please talk about something else? Maybe something vaguely related to life as we know it on this planet?"
    result = predict(sample_text, mdl, tok)
    label_str = "Sarcastic" if result["is_sarcastic"] else "Not Sarcastic"
    print(f"Expected: Sarcastic, Prediction: {label_str} (confidence: {result['confidence']:.3f})")

