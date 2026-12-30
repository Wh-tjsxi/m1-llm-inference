// The baseline: one number at a time, on one core, written to be read.
#include <algorithm>
#include <cmath>

#include "backend.hpp"

namespace m1 {

RopeTable::RopeTable(int max_positions, int head_dim, float theta) : half(head_dim / 2) {
  cos.reserve(static_cast<size_t>(max_positions) * half);
  sin.reserve(static_cast<size_t>(max_positions) * half);
  for (int pos = 0; pos < max_positions; ++pos) {
    for (int pair = 0; pair < half; ++pair) {
      // Early pairs spin quickly, late pairs slowly.
      const double angle = pos * std::pow(static_cast<double>(theta), -2.0 * pair / head_dim);
      cos.push_back(static_cast<float>(std::cos(angle)));
      sin.push_back(static_cast<float>(std::sin(angle)));
    }
  }
}

namespace {

float dot(const float* a, const float* b, int n) {
  float sum = 0;
  for (int i = 0; i < n; ++i) sum += a[i] * b[i];
  return sum;
}

// Subtracting the largest score first keeps exp() from overflowing and does not
// change the result.
void softmax(float* x, int n) {
  const float top = *std::max_element(x, x + n);
  float sum = 0;
  for (int i = 0; i < n; ++i) {
    x[i] = std::exp(x[i] - top);
    sum += x[i];
  }
  for (int i = 0; i < n; ++i) x[i] /= sum;
}

class ScalarBackend final : public Backend {
 public:
  const char* name() const override { return "scalar"; }

  void linear(float* out, const float* x, const Matrix& w, int tokens) const override {
    for (int t = 0; t < tokens; ++t) {
      for (int r = 0; r < w.rows; ++r) out[r] = dot(w.row(r), x, w.cols);
      out += w.rows;
      x += w.cols;
    }
  }

  void rmsnorm(float* out, const float* x, const float* weight, int rows, int dim,
               float eps) const override {
    for (int r = 0; r < rows; ++r) {
      const float mean_square = dot(x, x, dim) / static_cast<float>(dim);
      const float scale = 1.0f / std::sqrt(mean_square + eps);
      for (int i = 0; i < dim; ++i) out[i] = x[i] * scale * weight[i];
      out += dim;
      x += dim;
    }
  }

  void rope(float* x, int tokens, int heads, const RopeTable& table) const override {
    const int half = table.half;
    for (int t = 0; t < tokens; ++t) {
      const float* c = table.cos.data() + static_cast<size_t>(t) * half;
      const float* s = table.sin.data() + static_cast<size_t>(t) * half;
      for (int h = 0; h < heads; ++h) {
        // Qwen3 pairs element i with element i + half.
        for (int i = 0; i < half; ++i) {
          const float a = x[i], b = x[i + half];
          x[i] = a * c[i] - b * s[i];
          x[i + half] = a * s[i] + b * c[i];
        }
        x += 2 * half;
      }
    }
  }

  void swiglu(float* gate, const float* up, size_t n) const override {
    for (size_t i = 0; i < n; ++i) gate[i] = gate[i] / (1.0f + std::exp(-gate[i])) * up[i];
  }

  void attention(float* out, const float* q, const float* k, const float* v,
                 const AttentionShape& shape) const override {
    const auto [tokens, query_heads, kv_heads, dim] = shape;
    const int share = query_heads / kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
    std::vector<float> weights(tokens);

    for (int t = 0; t < tokens; ++t) {
      for (int h = 0; h < query_heads; ++h) {
        // Offset of this head's key and value inside token p.
        auto kv_at = [&](int p) { return (static_cast<size_t>(p) * kv_heads + h / share) * dim; };

        // How relevant is each token so far? Stopping at t is the causal mask.
        for (int p = 0; p <= t; ++p) weights[p] = dot(q, k + kv_at(p), dim) * scale;
        softmax(weights.data(), t + 1);

        // Blend the values in those proportions.
        std::fill_n(out, dim, 0.0f);
        for (int p = 0; p <= t; ++p) {
          const float* value = v + kv_at(p);
          for (int i = 0; i < dim; ++i) out[i] += weights[p] * value[i];
        }
        q += dim;
        out += dim;
      }
    }
  }
};

}  // namespace

std::unique_ptr<Backend> make_scalar_backend() { return std::make_unique<ScalarBackend>(); }

}  // namespace m1
