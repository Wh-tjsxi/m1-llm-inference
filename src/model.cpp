#include "model.hpp"

#include <stdexcept>
#include <string>

namespace m1 {

namespace {

Config read_config(const GgufFile& file) {
  if (const auto arch = file.text("general.architecture"); arch != "qwen3")
    throw std::runtime_error("only qwen3 models are supported, not " + arch);
  Config c{};
  c.layers = file.integer("qwen3.block_count");
  c.hidden = file.integer("qwen3.embedding_length");
  c.ffn = file.integer("qwen3.feed_forward_length");
  c.query_heads = file.integer("qwen3.attention.head_count");
  c.kv_heads = file.integer("qwen3.attention.head_count_kv");
  c.head_dim = file.integer("qwen3.attention.key_length");
  c.vocab = file.array_size("tokenizer.ggml.tokens");
  c.rope_theta = file.real("qwen3.rope.freq_base");
  c.norm_eps = file.real("qwen3.attention.layer_norm_rms_epsilon");
  if (c.layers <= 0 || c.hidden <= 0 || c.ffn <= 0 || c.query_heads <= 0 || c.kv_heads <= 0 ||
      c.head_dim <= 0 || c.vocab <= 0 || c.head_dim % 2 != 0 || c.query_heads % c.kv_heads != 0)
    throw std::runtime_error("the model file describes an impossible model");
  return c;
}

}  // namespace

Model::Model(const GgufFile& file) : config(read_config(file)) {
  const Config& c = config;
  embedding = file.tensor("token_embd.weight", c.vocab, c.hidden);
  final_norm = file.tensor("output_norm.weight", 1, c.hidden);
  lm_head = file.has_tensor("output.weight") ? file.tensor("output.weight", c.vocab, c.hidden)
                                             : embedding;

  const int q_dim = c.query_heads * c.head_dim;
  const int kv_dim = c.kv_heads * c.head_dim;
  for (int i = 0; i < c.layers; ++i) {
    auto get = [&](const char* name, int rows, int cols) {
      return file.tensor("blk." + std::to_string(i) + "." + name + ".weight", rows, cols);
    };
    layers.push_back({
        .attn_norm = get("attn_norm", 1, c.hidden),
        .q = get("attn_q", q_dim, c.hidden),
        .k = get("attn_k", kv_dim, c.hidden),
        .v = get("attn_v", kv_dim, c.hidden),
        .q_norm = get("attn_q_norm", 1, c.head_dim),
        .k_norm = get("attn_k_norm", 1, c.head_dim),
        .attn_out = get("attn_output", c.hidden, q_dim),
        .ffn_norm = get("ffn_norm", 1, c.hidden),
        .gate = get("ffn_gate", c.ffn, c.hidden),
        .up = get("ffn_up", c.ffn, c.hidden),
        .down = get("ffn_down", c.hidden, c.ffn),
    });
  }
}

}  // namespace m1
