"""Greedy River-1 base completion with the original tokenizer and llama-river1."""
import argparse
import json
from pathlib import Path
import subprocess

from tokenizers import Tokenizer


def generate(args):
    meta = args.root / "meta"
    config = json.loads((meta / "config.json").read_text())
    tokenizer = Tokenizer.from_file(str(meta / "tokenizer.json"))
    ids = [config["bos_token_id"]] + tokenizer.encode(args.prompt, add_special_tokens=False).ids
    if args.tokens < 1 or len(ids) + args.tokens - 1 > config["max_position_embeddings"]:
        raise ValueError("invalid generation length")
    command = [args.binary, str(args.root), "-", "--threads", str(args.threads),
               "--predict", str(args.tokens)]
    generated = []
    output = subprocess.check_output(command, input=json.dumps(ids), text=True)
    for line in output.splitlines():
        row = json.loads(line)
        if "generated" in row:
            generated.append(row["generated"])
    if not generated:
        raise RuntimeError("no tokens generated")
    return tokenizer.decode(generated, skip_special_tokens=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("prompt")
    parser.add_argument("--binary", default="llama-river1")
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    print(generate(parser.parse_args()))
