// Checks the backend's math on small inputs with known answers. Needs no model.
#include <cmath>
#include <cstdio>
#include <vector>

#include "../src/backend.hpp"

static int failures = 0;

static void expect(const char* what, const std::vector<float>& got,
                   const std::vector<float>& want) {
  bool ok = got.size() == want.size();
  for (size_t i = 0; ok && i < got.size(); ++i) ok = std::fabs(got[i] - want[i]) < 1e-5f;
  if (!ok) ++failures;
  std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
}

int main() {
  const auto backend = m1::make_scalar_backend();

  {
    const std::vector<float> w{1, 2, 3, 4, 5, 6}, x{1, 1, 1, 1, 0, -1};
    std::vector<float> out(4);
    backend->linear(out.data(), x.data(), {w.data(), 2, 3}, 2);
    expect("linear multiplies each token by the matrix", out, {6, 15, -2, -2});
  }
  {
    const std::vector<float> weight{1, 2};
    std::vector<float> x{3, 4};  // root mean square = sqrt(12.5)
    backend->rmsnorm(x.data(), x.data(), weight.data(), 1, 2, 0);
    expect("rmsnorm scales to unit RMS, in place", x, {0.8485281f, 2.2627417f});
  }
  {
    std::vector<float> gate{0, 1, -1}, up{5, 2, 2};
    backend->swiglu(gate.data(), up.data(), 3);
    expect("swiglu gates with silu", gate, {0, 1.4621172f, -0.5378828f});
  }
  {
    // One pair with frequency 1, so token t turns by t radians.
    const m1::RopeTable table(2, 2, 10000);
    std::vector<float> x{1, 0, 1, 0};
    backend->rope(x.data(), 2, 1, table);
    expect("rope leaves token 0 alone and turns token 1", x,
           {1, 0, std::cos(1.0f), std::sin(1.0f)});
  }
  {
    // Zero queries score every visible token equally: a running average.
    const std::vector<float> q(6, 0), k(6, 0), v{1, 10, 3, 20, 8, 60};
    std::vector<float> out(6);
    backend->attention(out.data(), q.data(), k.data(), v.data(), {3, 1, 1, 2});
    expect("attention is causal", out, {1, 10, 2, 15, 4, 30});
  }
  {
    // Four query heads, two key/value heads: heads 0-1 share the first.
    const std::vector<float> q(4, 1), k(2, 1), v{7, 9};
    std::vector<float> out(4);
    backend->attention(out.data(), q.data(), k.data(), v.data(), {1, 4, 2, 1});
    expect("query heads share key/value heads", out, {7, 7, 9, 9});
  }
  {
    // Scores 0 and ln(3) become weights 1/4 and 3/4.
    const std::vector<float> q{0, 1}, k{0, std::log(3.0f)}, v{4, 8};
    std::vector<float> out(2);
    backend->attention(out.data(), q.data(), k.data(), v.data(), {2, 1, 1, 1});
    expect("attention weights follow softmax", out, {4, 7});
  }
  return failures != 0;
}
