# From a file of numbers to a sentence, step by step

Each step names the part of the
[course video](https://www.youtube.com/watch?v=ASsL_czEuLA) it follows and the
code that implements it. Every measurement was taken with this repository on an
M1 Pro with 16 GB of memory.

**What the program does.** A language model takes a list of tokens (pieces of
text) and gives every token in its vocabulary a score for coming next. Pick the
highest, append it, repeat. Everything below is one pass of that loop.

## 1. Get the model and convert it

Video: [downloading Qwen3](https://www.youtube.com/watch?v=ASsL_czEuLA&t=1764s),
[safetensors to GGUF](https://www.youtube.com/watch?v=ASsL_czEuLA&t=2141s) ·
Code: [tools/get_model.sh](../tools/get_model.sh)

Qwen publishes the weights as safetensors, with the settings and tokenizer in
separate files. GGUF puts all of it in one file that is easy to read from C++.

The published weights are BF16, 2 bytes each. The conversion widens them to F32,
4 bytes each, because the M1 Pro has no BF16 instructions
(`sysctl hw.optional.arm.FEAT_BF16` prints 0) and the baseline should be simple.
[BF16](https://www.youtube.com/watch?v=ASsL_czEuLA&t=6165s) is the top half of an
F32, so widening loses nothing. It does double the file, from 1.5 GB to 3.0 GB.

## 2. Open a 3 GB file without reading it

Video: [the GGUF format](https://www.youtube.com/watch?v=ASsL_czEuLA&t=6939s),
[mmap](https://www.youtube.com/watch?v=ASsL_czEuLA&t=8111s) ·
Code: [src/gguf_file.cpp](../src/gguf_file.cpp)

`mmap` makes the file appear as memory. Nothing is copied: the operating system
loads a page the first time it is touched. A weight matrix is then a pointer into
the file plus its size ([`Matrix`](../src/backend.hpp)).

The loader checks each tensor's type, shape and bounds, so a wrong or truncated
file gives an error message instead of nonsense or a crash.

## 3. Turn text into tokens

Video: [tokenization](https://www.youtube.com/watch?v=ASsL_czEuLA&t=14194s),
[byte pair encoding](https://www.youtube.com/watch?v=ASsL_czEuLA&t=14917s) ·
Code: [src/tokenizer.cpp](../src/tokenizer.cpp)

"The capital of France is" becomes 5 ids. As in the video, llama.cpp does this
using the vocabulary in the GGUF file, loaded with `vocab_only` so that none of
its model code is involved.

## 4. The model's shape

Video: [model.hpp](https://www.youtube.com/watch?v=ASsL_czEuLA&t=26444s) ·
Code: [src/model.cpp](../src/model.cpp)

| | Qwen3-0.6B |
|---|---|
| Layers | 28 |
| Vector per token (hidden size) | 1024 |
| MLP width | 3072 |
| Query heads / key-value heads | 16 / 8 |
| Numbers per head | 128 |

## 5. The math

Video: [the transformer, by hand](https://www.youtube.com/watch?v=ASsL_czEuLA&t=19280s),
[backend_scalar.cpp](https://www.youtube.com/watch?v=ASsL_czEuLA&t=30448s) ·
Code: [src/backend_scalar.cpp](../src/backend_scalar.cpp)

| Operation | What it is for | Video |
|---|---|---|
| `linear` | Matrix times vector: one dot product per output. This is where the learned weights act. | [8:48:07](https://www.youtube.com/watch?v=ASsL_czEuLA&t=31687s) |
| `rmsnorm` | Rescales a vector so that values stay in a stable range through 28 layers. | [8:35:33](https://www.youtube.com/watch?v=ASsL_czEuLA&t=30933s) |
| `rope` | Rotates queries and keys by an angle that depends on position. Without it, attention could not tell word order. | [8:41:16](https://www.youtube.com/watch?v=ASsL_czEuLA&t=31276s) |
| `attention` | Each token compares its query with the keys of the tokens before it, and takes a weighted average of their values. | [8:56:16](https://www.youtube.com/watch?v=ASsL_czEuLA&t=32176s) |
| `swiglu` | The nonlinear step in the MLP: one projection decides how much of the other gets through. | [8:52:34](https://www.youtube.com/watch?v=ASsL_czEuLA&t=31954s) |

Details that are easy to get wrong:

- **The causal mask is a loop bound.** Token `t` only looks at positions `0..t`,
  so there is no mask to store.
- **Shared key-value heads.** Two query heads use each key-value head
  ([grouped query attention](https://www.youtube.com/watch?v=ASsL_czEuLA&t=22709s)).
- **Softmax subtracts the largest score first.** The result is the same, and
  `exp` cannot overflow.
- **RoPE pairs element `i` with `i + 64`**, not with its neighbour. That is
  Qwen3's convention; other models differ.
- **[QK norm](https://www.youtube.com/watch?v=ASsL_czEuLA&t=22943s).** Qwen3 also
  normalizes every query and key head, before the rotation.

[tests/test_backend.cpp](../tests/test_backend.cpp) checks these operations on
inputs small enough to work out by hand.

## 6. The forward pass

Video: [engine.cpp](https://www.youtube.com/watch?v=ASsL_czEuLA&t=34385s) ·
Code: [src/engine.cpp](../src/engine.cpp)

```
tokens -> embedding -> [ + attention(norm(x)) -> + mlp(norm(x)) ] x 28 -> norm -> lm head -> scores
```

Each block adds its output to a running vector per token, the
[residual stream](https://www.youtube.com/watch?v=ASsL_czEuLA&t=20189s). Only the
last token's vector goes through the lm head, because only the next token is
wanted.

The engine calls the math through the [`Backend`](../src/backend.hpp) interface
and does not know how it is implemented.

## 7. Is it correct?

Video: [checking against PyTorch](https://www.youtube.com/watch?v=ASsL_czEuLA&t=37235s) ·
Code: [tools/verify.py](../tools/verify.py)

Fluent text is weak evidence, since a subtle bug can still produce sentences. So
the scores are compared with the official implementation in PyTorch. KL divergence
measures how far apart two probability distributions are; 0 means identical.

| Prompt | Tokens | Next token | KL divergence | Largest score difference |
|---|---|---|---|---|
| The capital of France is | 5 | ` Paris` | 2.19e-10 | 8.39e-05 |
| def fibonacci(n): | 5 | ` if` | 4.57e-11 | 6.44e-05 |
| Water boils at 100 degrees | 8 | ` Celsius` | 1.02e-10 | 8.38e-05 |
| 东京是日本的 | 4 | `首都` | 4.81e-11 | 8.20e-05 |
| Once upon a time, in a village by the sea, … | 19 | ` was` | 4.33e-11 | 5.25e-05 |

Token ids and top-5 predictions match on all five. The remaining differences are
the size expected when 32-bit additions happen in another order. The check covers
short prompts only.

## 8. How fast is it?

Video: [how fast is it?](https://www.youtube.com/watch?v=ASsL_czEuLA&t=37810s) ·
Code: [src/profiler.hpp](../src/profiler.hpp)

16 tokens after a 5-token prompt took 78.48 s, or **0.204 tokens/s**.

| Operation | Time (ms) | Share |
|---|---:|---:|
| MLP gate + up | 29,324 | 37.4% |
| Q/K/V projection | 19,575 | 24.9% |
| MLP down | 16,082 | 20.5% |
| Attention output | 10,507 | 13.4% |
| lm head | 2,851 | 3.6% |
| Everything else | 130 | 0.2% |

**All the time goes to `linear`.** The first five rows are the same function with
different weights, and together they take 99.8%. Attention scoring itself is 0.1%
at this length.

**Most of the work is repeated.** Nothing is kept between tokens, so the 16 passes
process 5, 6, 7, … 20 tokens: 200 in total, to produce 16.

**The arithmetic adds up.** A pass uses 440.4 million layer weights per token it
processes, plus 155.6 million in the lm head:

```
200 x 440.4M + 16 x 155.6M = 90.6 billion multiply-adds
90.6 billion / 78.48 s     = 1.15 billion per second
```

Three separate 4-token runs (10.61 to 10.63 s each) work out to 1.14 billion per
second, so the speed of the engine is steady and tokens/s falls only because the
text gets longer.

This is the baseline. Any optimization from here has a number to beat, a profile
that says where to look, and a check that the answers have not changed.
