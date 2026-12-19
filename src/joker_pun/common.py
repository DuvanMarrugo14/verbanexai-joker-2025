import json
import pathlib

import torch

BASE_MODEL = "facebook/mbart-large-50-many-to-many-mmt"
SRC_LANG, TGT_LANG = "en_XX", "fr_XX"


def load_json(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def save_json(data, path):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def chunk(items, n):
    for i in range(0, len(items), n):
        yield items[i : i + n]


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def find_pun(sentence, pun_map):
    lowered = sentence.lower()
    return next(((eng, fra) for eng, fra in pun_map.items() if eng.lower() in lowered), None)
