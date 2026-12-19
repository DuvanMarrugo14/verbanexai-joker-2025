"""Add a sentiment label and ARPAbet phonemes to every sentence."""

import argparse
import warnings

import nltk
import torch
from g2p_en import G2p
from transformers import pipeline

from joker_pun.common import load_json, save_json

NLTK_RESOURCES = (
    ("averaged_perceptron_tagger_eng", "taggers"),
    ("averaged_perceptron_tagger", "taggers"),
    ("cmudict", "corpora"),
)
FALLBACK_SENTIMENT = "distilbert-base-uncased-finetuned-sst-2-english"


def ensure_nltk():
    for resource, kind in NLTK_RESOURCES:
        try:
            nltk.data.find(f"{kind}/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)


def load_sentiment_model(model_name, batch_size=32):
    device = 0 if torch.cuda.is_available() else -1
    try:
        return pipeline("sentiment-analysis", model=model_name, batch_size=batch_size, device=device)
    except (ValueError, OSError) as exc:
        warnings.warn(f"Could not load {model_name} ({exc}), using {FALLBACK_SENTIMENT}", stacklevel=2)
        return pipeline("sentiment-analysis", model=FALLBACK_SENTIMENT, batch_size=batch_size, device=device)


def enrich(data, sentiment, g2p):
    texts = [ex["en"] for ex in data]
    for ex, label, text in zip(data, sentiment(texts), texts):
        ex["sent"] = label["label"].upper()
        ex["phon"] = " ".join(g2p(text.lower()))
        ex.setdefault("fr", "")
    return data


def main(argv=None):
    ap = argparse.ArgumentParser(prog="joker features", description=__doc__)
    ap.add_argument("--in_train", required=True)
    ap.add_argument("--in_test", required=True)
    ap.add_argument("--out_train", default="data/train_features.json")
    ap.add_argument("--out_test", default="data/test_features.json")
    ap.add_argument("--sent_model", default="cardiffnlp/twitter-roberta-base-sentiment-latest")
    args = ap.parse_args(argv)

    ensure_nltk()
    sentiment = load_sentiment_model(args.sent_model)
    g2p = G2p()
    for src, dst in ((args.in_train, args.out_train), (args.in_test, args.out_test)):
        data = enrich(load_json(src), sentiment, g2p)
        save_json(data, dst)
        print(f"{len(data):,} sentences saved to {dst}")
