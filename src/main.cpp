#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>

#include "engine.hpp"
#include "tokenizer.hpp"

namespace {

constexpr const char* kUsage =
    "usage: m1-llm --model FILE [options]\n"
    "  --prompt TEXT       text to continue (default: \"The capital of France is\")\n"
    "  --max-tokens N      how many tokens to generate (default: 16)\n"
    "  --profile           print where the time went\n"
    "  --show-tokens       print the prompt's token ids\n"
    "  --dump-logits FILE  write the scores after the prompt as raw float32\n";

struct Options {
  std::string model;
  std::string prompt = "The capital of France is";
  std::string dump_logits;
  int max_tokens = 16;
  bool profile = false;
  bool show_tokens = false;
};

Options parse(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 == argc) throw std::invalid_argument(flag + " needs a value");
      return argv[++i];
    };
    if (flag == "--model") {
      o.model = value();
    } else if (flag == "--prompt") {
      o.prompt = value();
    } else if (flag == "--dump-logits") {
      o.dump_logits = value();
    } else if (flag == "--max-tokens") {
      const std::string text = value();
      const char* end = text.data() + text.size();
      const auto [stop, error] = std::from_chars(text.data(), end, o.max_tokens);
      if (error != std::errc{} || stop != end || o.max_tokens < 1)
        throw std::invalid_argument("--max-tokens needs a positive number");
    } else if (flag == "--profile") {
      o.profile = true;
    } else if (flag == "--show-tokens") {
      o.show_tokens = true;
    } else {
      throw std::invalid_argument("unknown option " + flag);
    }
  }
  if (o.model.empty()) throw std::invalid_argument("--model is required");
  return o;
}

double seconds_since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

void run(const Options& o) {
  const m1::GgufFile file(o.model);
  const m1::Tokenizer tokenizer(o.model);
  const m1::Model model(file);
  const auto backend = m1::make_scalar_backend();

  std::vector<int> tokens = tokenizer.encode(o.prompt);
  const size_t prompt_tokens = tokens.size();
  if (o.show_tokens) {
    std::fprintf(stderr, "tokens:");
    for (int t : tokens) std::fprintf(stderr, " %d", t);
    std::fprintf(stderr, "\n");
  }

  m1::Engine engine(model, *backend, static_cast<int>(prompt_tokens) + o.max_tokens);
  std::printf("%s", o.prompt.c_str());
  std::fflush(stdout);

  double first = 0;
  int generated = 0;
  const auto start = std::chrono::steady_clock::now();
  while (generated < o.max_tokens) {
    const auto& logits = engine.forward(tokens);
    if (generated == 0) {
      first = seconds_since(start);
      if (!o.dump_logits.empty()) {
        std::ofstream out(o.dump_logits, std::ios::binary);
        out.write(reinterpret_cast<const char*>(logits.data()),
                  static_cast<std::streamsize>(logits.size() * sizeof(float)));
        if (!out.flush()) throw std::runtime_error("cannot write " + o.dump_logits);
      }
    }
    // Greedy decoding: always take the highest score.
    const int next =
        static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    ++generated;
    if (tokenizer.ends_text(next)) break;
    std::printf("%s", tokenizer.decode(next).c_str());
    std::fflush(stdout);
    tokens.push_back(next);
  }
  const double total = seconds_since(start);

  std::printf("\n");
  std::fflush(stdout);
  std::fprintf(stderr,
               "\nbackend: %s | prompt: %zu tokens | first token: %.2f s\n"
               "generated %d tokens in %.2f s = %.3f tokens/s\n",
               backend->name(), prompt_tokens, first, generated, total, generated / total);
  if (o.profile) engine.profiler().report(stderr);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    run(parse(argc, argv));
  } catch (const std::invalid_argument& e) {
    std::fprintf(stderr, "error: %s\n\n%s", e.what(), kUsage);
    return 2;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
