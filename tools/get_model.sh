#!/bin/bash
# Downloads Qwen3-0.6B (1.5 GB) and converts it to a 32-bit float GGUF file.
# Run from the project root after `cmake -B build`, which fetches the converter.
# PYTHON must have torch, transformers, numpy and sentencepiece installed.
set -euo pipefail

PYTHON=${PYTHON:-.venv/bin/python}
source=https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main
dir=models/Qwen3-0.6B
sha256=f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b

mkdir -p "$dir"
for file in config.json generation_config.json tokenizer.json tokenizer_config.json \
            merges.txt vocab.json model.safetensors; do
  if [ ! -f "$dir/$file" ]; then
    echo "downloading $file"
    curl -fL --progress-bar -o "$dir/$file.part" "$source/$file"
    mv "$dir/$file.part" "$dir/$file"
  fi
done
echo "$sha256  $dir/model.safetensors" | shasum -a 256 -c

"$PYTHON" build/_deps/llama_cpp-src/convert_hf_to_gguf.py "$dir" \
  --outtype f32 --outfile models/qwen3-0.6b-f32.gguf
