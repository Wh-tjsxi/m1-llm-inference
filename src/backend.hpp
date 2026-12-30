// The math a transformer needs, behind an interface. The engine decides what to
// compute and in which order; a backend decides how. A faster backend can be
// added later without touching the engine.
#pragma once

#include <memory>
#include <vector>

namespace m1 {

// A row-major view of weights that live in the memory-mapped model file.
struct Matrix {
  const float* data = nullptr;
  int rows = 0;  // output size
  int cols = 0;  // input size

  const float* row(int r) const { return data + static_cast<size_t>(r) * cols; }
};

// cos and sin of every (position, pair) rotation angle, computed once.
struct RopeTable {
  RopeTable(int max_positions, int head_dim, float theta);

  int half;  // rotated pairs per head
  std::vector<float> cos, sin;  // [position][pair]
};

struct AttentionShape {
  int tokens;
  int query_heads;
  int kv_heads;  // each one is shared by query_heads / kv_heads query heads
  int head_dim;
};

class Backend {
 public:
  virtual ~Backend() = default;
  virtual const char* name() const = 0;

  // out[t] = w * x[t] for each of `tokens` vectors.
  virtual void linear(float* out, const float* x, const Matrix& w, int tokens) const = 0;

  // Scales each row to unit root-mean-square, then by a learned weight.
  // out may alias x.
  virtual void rmsnorm(float* out, const float* x, const float* weight, int rows, int dim,
                       float eps) const = 0;

  // Rotates x[token][head][head_dim] in place; the token index is the position.
  virtual void rope(float* x, int tokens, int heads, const RopeTable& table) const = 0;

  // gate = silu(gate) * up
  virtual void swiglu(float* gate, const float* up, size_t n) const = 0;

  // Each token attends to itself and to earlier tokens only.
  virtual void attention(float* out, const float* q, const float* k, const float* v,
                         const AttentionShape& shape) const = 0;
};

std::unique_ptr<Backend> make_scalar_backend();

}  // namespace m1
