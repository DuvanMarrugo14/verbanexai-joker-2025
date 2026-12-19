import importlib
import sys

COMMANDS = {
    "tag": ("tagging", "tag puns with the dictionary and oversample them"),
    "features": ("features", "add sentiment labels and ARPAbet phonemes"),
    "finetune": ("finetune", "full fine-tuning of mBART-50"),
    "lora": ("lora", "LoRA fine-tuning of mBART-50"),
    "decode": ("decode", "translate with dictionary-guided forced decoding"),
    "evaluate": ("evaluate", "translate and score with BLEU or BERTScore"),
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print("usage: joker <command> [options]\n\ncommands:")
        for name, (_, help_text) in COMMANDS.items():
            print(f"  {name:<10}{help_text}")
        sys.exit(0 if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help") else 2)
    module = importlib.import_module(f"joker_pun.{COMMANDS[sys.argv[1]][0]}")
    module.main(sys.argv[2:])


if __name__ == "__main__":
    main()
