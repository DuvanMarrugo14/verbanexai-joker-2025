"""Add a sentiment label and ARPAbet phonemes to every sentence."""

import argparse
import json
import pathlib
import warnings

import nltk
import torch
from g2p_en import G2p
from transformers import pipeline

for resource, kind in (
    ("averaged_perceptron_tagger_eng", "taggers"),
    ("averaged_perceptron_tagger", "taggers"),
    ("cmudict", "corpora"),
):
    try:
        nltk.data.find(f"{kind}/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)


def load_sentiment_model(model_name, batch_size=32):
    device = 0 if torch.cuda.is_available() else -1
    try:
        return pipeline("sentiment-analysis", model=model_name, batch_size=batch_size, device=device)
    except (ValueError, OSError) as exc:
        fallback = "distilbert-base-uncased-finetuned-sst-2-english"
        warnings.warn(f"Could not load {model_name} ({exc}), using {fallback}", RuntimeWarning, stacklevel=2)
        return pipeline("sentiment-analysis", model=fallback, batch_size=batch_size, device=device)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in_train", required=True)
    ap.add_argument("--in_test", required=True)
    ap.add_argument("--out_train", required=True)
    ap.add_argument("--out_test", required=True)
    ap.add_argument("--sent_model", default="cardiffnlp/twitter-roberta-base-sentiment-latest")
    args = ap.parse_args()

    senti = load_sentiment_model(args.sent_model)
    g2p = G2p()

    def enrich(in_path, out_path):
        data = json.loads(pathlib.Path(in_path).read_text(encoding="utf-8"))
        texts = [ex["en"] for ex in data]
        labels = senti(texts)
        phonemes = [" ".join(g2p(t.lower())) for t in texts]
        for ex, label, phon in zip(data, labels, phonemes):
            ex["sent"] = label["label"].upper()
            ex["phon"] = phon
            ex.setdefault("fr", "")
        out_path = pathlib.Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{len(data):,} sentences saved to {out_path}")

    enrich(args.in_train, args.out_train)
    enrich(args.in_test, args.out_test)


if __name__ == "__main__":
    main()
