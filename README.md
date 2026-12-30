# m1-llm-inference

A large language model running on the CPU of an Apple M1 Pro, with the
transformer written out in plain C++. It loads
[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) and generates text:

```
$ ./build/m1-llm --model models/qwen3-0.6b-f32.gguf
The capital of France is Paris. The capital of Italy is Rome. The capital of Spain is Madrid.
```

This is the **scalar baseline**: one core, one number at a time, nothing cached.
It is slow on purpose. It is correct, it is measured, and it is the reference
that every later optimization has to beat without changing the answers.

The project follows Rivaan Ranawat's course
[How AI Inference Works (By Building an LLM Engine)](https://www.youtube.com/watch?v=ASsL_czEuLA)
up to its scalar engine. **[docs/walkthrough.md](docs/walkthrough.md) explains
each step**, with links to the matching moments in the video.

## Results

Measured on an M1 Pro (8 performance + 2 efficiency cores, 16 GB).

| | |
|---|---|
| Speed | 0.204 tokens/s (16 tokens after a 5-token prompt, 78.5 s) |
| Time spent in matrix multiplication | 99.8% |
| Largest KL divergence from PyTorch | 2.2e-10 over 5 prompts |
| Top-5 predictions | the same as PyTorch on all 5 prompts |

The tokens/s figure depends on length, because every new token recomputes the
whole text: generating only 4 tokens runs at 0.377 tokens/s.

## Run it

Needs an Apple silicon Mac, about 5 GB of disk, CMake and Ninja
(`brew install cmake ninja`), and Python 3 for the model conversion.

```bash
# 1. Build. This also downloads llama.cpp, used to read GGUF files and tokenize.
cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build

# 2. Download Qwen3-0.6B and convert it to GGUF.
python3 -m venv .venv
.venv/bin/pip install torch transformers numpy sentencepiece
tools/get_model.sh

# 3. Generate text and see where the time goes.
./build/m1-llm --model models/qwen3-0.6b-f32.gguf --profile

# 4. Compare the engine with PyTorch.
.venv/bin/python tools/verify.py build/m1-llm models/qwen3-0.6b-f32.gguf models/Qwen3-0.6B
```

`--prompt TEXT` and `--max-tokens N` change what is generated. The model
continues text; there is no chat mode.

## Code map

| File | Role |
|---|---|
| [src/gguf_file.cpp](src/gguf_file.cpp) | Memory-maps the model file and finds tensors in it |
| [src/tokenizer.cpp](src/tokenizer.cpp) | Text to token ids and back |
| [src/model.cpp](src/model.cpp) | Reads the model's sizes and checks every weight's shape |
| [src/backend.hpp](src/backend.hpp) | The math the engine needs, as an interface |
| [src/backend_scalar.cpp](src/backend_scalar.cpp) | That math, one number at a time |
| [src/engine.cpp](src/engine.cpp) | The forward pass |
| [src/profiler.hpp](src/profiler.hpp) | Times each kind of operation |
| [tests/test_backend.cpp](tests/test_backend.cpp) | Checks the math on small known answers |
| [tools/verify.py](tools/verify.py) | Compares the whole engine with PyTorch |

## Not done yet

There is no KV cache, SIMD, multithreading or quantization so far. The engine
talks to the math through `Backend`, so a faster backend can be added next to the
scalar one and checked against it.

## Credits

- [Course](https://www.youtube.com/watch?v=ASsL_czEuLA) and
  [reference repository](https://github.com/RivaanRanawat/cpuinfer) by Rivaan
  Ranawat. The roadmap is theirs; the code here is a separate implementation.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) reads the GGUF header,
  tokenizes, and converts the model.
- [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) (Apache 2.0) by the Qwen
  team. The weights are not part of this repository.
