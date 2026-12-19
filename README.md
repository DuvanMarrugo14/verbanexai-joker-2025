# verbanexai-joker-2025

[![Paper](https://img.shields.io/badge/paper-CEUR%20Vol--4038-39ff14)](https://ceur-ws.org/Vol-4038/paper_226.pdf)

Code for the UTBNLP submission to [CLEF JOKER 2025](https://www.joker-project.com/) Task 2: translating English puns into French so the joke still works. The system fine-tunes mBART-50, tags puns with a bilingual pun dictionary, adds phoneme and sentiment features, and forces the dictionary's French pun into the output during beam search.

## Results

Official BLEU scores for JOKER 2025 Task 2:

| System | BLEU | Rank |
|---|---|---|
| Full fine-tuning | **32.82** | 22 |
| LoRA | 28.17 | 27 |
| LoRA, refined | 27.57 | 32 |

After the organizers' manual evaluation, which counts how many translations keep the wordplay, the team placed **5th overall**.

Full fine-tuning keeps double meanings that the LoRA runs translate literally:

> **EN:** A skier retired because he was going downhill.
> **FR:** Le skieur a pris sa retraite car il n'arrivait plus à remonter la pente.

## Run it

You need [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU with CUDA 12.1.

```bash
git clone https://github.com/DuvanMarrugo14/verbanexai-joker-2025.git
cd verbanexai-joker-2025
uv sync
```

The JOKER data is shared by the lab organizers with registered participants and may only be used for CLEF activities, so it is not in this repository. Put the files in `data/`, together with a pun dictionary that maps English pun words to French ones:

```json
{"dough": "blé", "interest": "intérêt"}
```

Then run the pipeline:

```bash
uv run python tag_and_augment.py --train_in data/train.json --test_in data/test.json \
    --pun_dict data/pun_dict.json --train_out data/train_tagged.json --test_out data/test_tagged.json
uv run python add_features.py --in_train data/train_tagged.json --in_test data/test_tagged.json \
    --out_train data/train_features.json --out_test data/test_features.json

uv run python finetune_mbart.py --train data/train_features.json --test data/test_features.json
uv run python train_mbart_lora.py --train data/train_tagged.json --test data/test_tagged.json

uv run python decode_with_force.py --ckpt mbart-pun-checkpoint --test data/test.json \
    --pun_dict data/pun_dict.json --out output/predictions.json
```

`evaluate_mbart.py` translates a file and reports BLEU or BERTScore when it has French references.

## Citation

```bibtex
@inproceedings{marrugo2025utbnlp,
  title     = {{UTBNLP} at {CLEF} {JOKER} 2025 Task 2: {mBART-50} Fine-Tuning with Dictionary-Guided Forced Decoding and Phoneme-Based Techniques for English-French Pun Translation},
  author    = {Marrugo-Tob{\'o}n, Duvan Andres and Jimenez, Jeison D. and Serrano, Jairo E. and Martinez-Santos, Juan C. and Puertas, Edwin},
  booktitle = {Working Notes of CLEF 2025, Conference and Labs of the Evaluation Forum},
  series    = {CEUR Workshop Proceedings},
  volume    = {4038},
  year      = {2025},
  url       = {https://ceur-ws.org/Vol-4038/paper_226.pdf}
}
```

## License

[GPL-3.0](LICENSE)
