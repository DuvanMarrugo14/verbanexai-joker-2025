from transformers import MBart50TokenizerFast, MBartForConditionalGeneration

from joker_pun.common import SRC_LANG, TGT_LANG, get_device


def load_model(checkpoint):
    tok = MBart50TokenizerFast.from_pretrained(checkpoint, src_lang=SRC_LANG, tgt_lang=TGT_LANG)
    model = MBartForConditionalGeneration.from_pretrained(checkpoint).to(get_device()).eval()
    return tok, model


def to_records(data, preds, run_id):
    return [
        {"run_id": run_id, "manual": 0, "id_en": ex["id_en"], "en": ex["en"], "fr": pred}
        for ex, pred in zip(data, preds)
    ]
