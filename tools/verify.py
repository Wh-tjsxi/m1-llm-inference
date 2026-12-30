"""Compare the engine with the official PyTorch implementation.

For each prompt, checks that both produce the same token ids and measures how
far apart their next-token predictions are.

usage: python tools/verify.py ENGINE GGUF_FILE HF_MODEL_DIR
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    ",
    "Water boils at 100 degrees",
    "东京是日本的",
    "Once upon a time, in a village by the sea, there lived an old clockmaker who",
]
MAX_KL = 1e-6


def log_softmax(x):
    x = x.astype(np.float64)
    x = x - x.max()
    return x - np.log(np.exp(x).sum())


def main():
    engine, gguf, model_dir = sys.argv[1:]
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32)
    failed = False

    for prompt in PROMPTS:
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        with torch.no_grad():
            reference = model(torch.tensor([ids])).logits[0, -1].numpy()

        with tempfile.TemporaryDirectory() as tmp:
            dump = Path(tmp) / "logits.f32"
            command = [engine, "--model", gguf, "--prompt", prompt, "--max-tokens", "1"]
            command += ["--show-tokens", "--dump-logits", str(dump)]
            log = subprocess.run(command, check=True, capture_output=True, text=True).stderr
            ours = np.fromfile(dump, dtype=np.float32)

        line = next(x for x in log.splitlines() if x.startswith("tokens:"))
        same_ids = [int(x) for x in line.split()[1:]] == ids
        p, q = log_softmax(reference), log_softmax(ours)
        kl = float(np.sum(np.exp(p) * (p - q)))
        same_top5 = np.array_equal(np.argsort(-reference)[:5], np.argsort(-ours)[:5])
        ok = same_ids and same_top5 and abs(kl) < MAX_KL
        failed |= not ok

        print(f"{'ok  ' if ok else 'FAIL'} {prompt!r}")
        print(
            f"     {len(ids)} tokens, same ids: {same_ids}, same top 5: {same_top5}, "
            f"KL: {kl:.2e}, largest logit difference: {np.abs(reference - ours).max():.2e}, "
            f"next: {tokenizer.decode([int(ours.argmax())])!r}"
        )
    sys.exit(failed)


if __name__ == "__main__":
    main()
