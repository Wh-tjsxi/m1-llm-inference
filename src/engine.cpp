#include "engine.hpp"

#include <algorithm>
#include <stdexcept>

namespace m1 {

Engine::Engine(const Model& model, const Backend& backend, int max_tokens)
    : model_(model),
      backend_(backend),
      max_tokens_(max_tokens),
      rope_(max_tokens, model.config.head_dim, model.config.rope_theta),
      logits_(static_cast<size_t>(model.config.vocab)) {}

const std::vector<float>& Engine::forward(const std::vector<int>& tokens) {
  const Config& c = model_.config;
  if (tokens.empty()) throw std::runtime_error("the prompt is empty");
  if (tokens.size() > static_cast<size_t>(max_tokens_))
    throw std::runtime_error("the text is longer than the engine's token limit");
  const int n = static_cast<int>(tokens.size());

  const size_t count = tokens.size();
  const size_t q_dim = static_cast<size_t>(c.query_heads) * c.head_dim;
  const size_t kv_dim = static_cast<size_t>(c.kv_heads) * c.head_dim;
  residual_.resize(count * c.hidden);
  block_.resize(count * c.hidden);
  q_.resize(count * q_dim);
  k_.resize(count * kv_dim);
  v_.resize(count * kv_dim);
  attended_.resize(count * q_dim);
  gate_.resize(count * c.ffn);
  up_.resize(count * c.ffn);

  profiler_.time(Op::Embed, [&] {
    for (size_t t = 0; t < count; ++t) {
      if (tokens[t] < 0 || tokens[t] >= c.vocab) throw std::runtime_error("invalid token id");
      std::copy_n(model_.embedding.row(tokens[t]), c.hidden, residual_.data() + t * c.hidden);
    }
  });

  for (const Layer& layer : model_.layers) {
    attention_block(layer, n);
    mlp_block(layer, n);
  }

  // Only the last token's vector predicts what comes next.
  const float* last = residual_.data() + (count - 1) * c.hidden;
  profiler_.time(Op::Norm, [&] {
    backend_.rmsnorm(block_.data(), last, model_.final_norm.data, 1, c.hidden, c.norm_eps);
  });
  profiler_.time(Op::LmHead,
                 [&] { backend_.linear(logits_.data(), block_.data(), model_.lm_head, 1); });
  return logits_;
}

// residual += out(attention(norm(residual))): tokens exchange information.
void Engine::attention_block(const Layer& layer, int tokens) {
  const Config& c = model_.config;
  profiler_.time(Op::Norm, [&] {
    backend_.rmsnorm(block_.data(), residual_.data(), layer.attn_norm.data, tokens, c.hidden,
                     c.norm_eps);
  });
  profiler_.time(Op::QkvProj, [&] {
    backend_.linear(q_.data(), block_.data(), layer.q, tokens);
    backend_.linear(k_.data(), block_.data(), layer.k, tokens);
    backend_.linear(v_.data(), block_.data(), layer.v, tokens);
  });
  profiler_.time(Op::Norm, [&] {  // Qwen3 also normalizes each query and key head
    backend_.rmsnorm(q_.data(), q_.data(), layer.q_norm.data, tokens * c.query_heads, c.head_dim,
                     c.norm_eps);
    backend_.rmsnorm(k_.data(), k_.data(), layer.k_norm.data, tokens * c.kv_heads, c.head_dim,
                     c.norm_eps);
  });
  profiler_.time(Op::Rope, [&] {
    backend_.rope(q_.data(), tokens, c.query_heads, rope_);
    backend_.rope(k_.data(), tokens, c.kv_heads, rope_);
  });
  profiler_.time(Op::Attention, [&] {
    backend_.attention(attended_.data(), q_.data(), k_.data(), v_.data(),
                       {tokens, c.query_heads, c.kv_heads, c.head_dim});
  });
  profiler_.time(Op::OutProj, [&] {
    backend_.linear(block_.data(), attended_.data(), layer.attn_out, tokens);
  });
  add_to_residual(tokens);
}

// residual += down(silu(gate(x)) * up(x)): each token is processed on its own.
void Engine::mlp_block(const Layer& layer, int tokens) {
  const Config& c = model_.config;
  profiler_.time(Op::Norm, [&] {
    backend_.rmsnorm(block_.data(), residual_.data(), layer.ffn_norm.data, tokens, c.hidden,
                     c.norm_eps);
  });
  profiler_.time(Op::MlpUp, [&] {
    backend_.linear(gate_.data(), block_.data(), layer.gate, tokens);
    backend_.linear(up_.data(), block_.data(), layer.up, tokens);
  });
  profiler_.time(Op::SwiGlu, [&] { backend_.swiglu(gate_.data(), up_.data(), gate_.size()); });
  profiler_.time(Op::MlpDown,
                 [&] { backend_.linear(block_.data(), gate_.data(), layer.down, tokens); });
  add_to_residual(tokens);
}

void Engine::add_to_residual(int tokens) {
  const size_t n = static_cast<size_t>(tokens) * model_.config.hidden;
  for (size_t i = 0; i < n; ++i) residual_[i] += block_[i];
}

}  // namespace m1
