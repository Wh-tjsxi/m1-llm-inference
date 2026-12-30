// The sizes and weights of a Qwen3 model.
#pragma once

#include <vector>

#include "gguf_file.hpp"

namespace m1 {

struct Config {
  int layers;
  int hidden;       // width of the residual stream
  int ffn;          // width inside the MLP
  int query_heads;
  int kv_heads;
  int head_dim;
  int vocab;
  float rope_theta;
  float norm_eps;
};

struct Layer {
  Matrix attn_norm, q, k, v, q_norm, k_norm, attn_out;
  Matrix ffn_norm, gate, up, down;
};

// Views into the mapped file, which must outlive the model.
struct Model {
  explicit Model(const GgufFile& file);

  Config config;
  Matrix embedding;  // [vocab][hidden]
  std::vector<Layer> layers;
  Matrix final_norm;
  Matrix lm_head;  // the embedding itself when the model ties the two
};

}  // namespace m1
