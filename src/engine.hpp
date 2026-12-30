// Runs the transformer: token ids in, one score per vocabulary entry out.
#pragma once

#include <vector>

#include "backend.hpp"
#include "model.hpp"
#include "profiler.hpp"

namespace m1 {

class Engine {
 public:
  Engine(const Model& model, const Backend& backend, int max_tokens);

  // Scores for the token that follows `tokens`. The baseline keeps nothing
  // between calls, so each call recomputes the whole sequence.
  const std::vector<float>& forward(const std::vector<int>& tokens);

  const Profiler& profiler() const { return profiler_; }

 private:
  void attention_block(const Layer& layer, int tokens);
  void mlp_block(const Layer& layer, int tokens);
  void add_to_residual(int tokens);

  const Model& model_;
  const Backend& backend_;
  int max_tokens_;
  RopeTable rope_;
  Profiler profiler_;

  std::vector<float> residual_;  // [tokens][hidden]
  std::vector<float> block_;     // a block's normalized input, then its output
  std::vector<float> q_, k_, v_, attended_;
  std::vector<float> gate_, up_;
  std::vector<float> logits_;
};

}  // namespace m1
