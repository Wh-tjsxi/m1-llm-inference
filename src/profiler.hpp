// Adds up wall-clock time per kind of operation.
#pragma once

#include <array>
#include <chrono>
#include <cstdio>

namespace m1 {

enum class Op { Embed, Norm, QkvProj, Rope, Attention, OutProj, MlpUp, SwiGlu, MlpDown, LmHead, Count };

class Profiler {
 public:
  // Runs fn and charges its duration to op.
  template <class Fn>
  void time(Op op, Fn&& fn) {
    const auto start = Clock::now();
    fn();
    auto& entry = entries_[static_cast<size_t>(op)];
    entry.seconds += std::chrono::duration<double>(Clock::now() - start).count();
    ++entry.calls;
  }

  void report(std::FILE* out) const {
    static constexpr std::array<const char*, kOps> names{
        "embedding", "rmsnorm",  "q/k/v projection", "rope",     "attention",
        "attention output", "mlp gate + up", "swiglu", "mlp down", "lm head"};
    double total = 0;
    for (const auto& e : entries_) total += e.seconds;
    std::fprintf(out, "\n%-18s %10s %7s %7s\n", "operation", "ms", "share", "calls");
    for (size_t i = 0; i < kOps; ++i) {
      const auto& e = entries_[i];
      std::fprintf(out, "%-18s %10.1f %6.1f%% %7ld\n", names[i], e.seconds * 1e3,
                   total > 0 ? 100 * e.seconds / total : 0.0, e.calls);
    }
    std::fprintf(out, "%-18s %10.1f\n", "total", total * 1e3);
  }

 private:
  using Clock = std::chrono::steady_clock;
  static constexpr size_t kOps = static_cast<size_t>(Op::Count);
  struct Entry {
    double seconds = 0;
    long calls = 0;
  };
  std::array<Entry, kOps> entries_{};
};

}  // namespace m1
