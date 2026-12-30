// Read-only access to a GGUF model file. The weights are memory-mapped: they are
// never copied, and the OS reads a page from disk the first time it is touched.
#pragma once

#include <cstddef>
#include <memory>
#include <string>

#include "backend.hpp"

struct gguf_context;

namespace m1 {

class GgufFile {
 public:
  explicit GgufFile(const std::string& path);

  bool has_tensor(const std::string& name) const;

  // These throw if the entry is missing or has another type or shape.
  int integer(const std::string& key) const;
  float real(const std::string& key) const;
  std::string text(const std::string& key) const;
  int array_size(const std::string& key) const;
  Matrix tensor(const std::string& name, int rows, int cols) const;

 private:
  struct Unmap {
    size_t size;
    void operator()(std::byte* p) const;
  };
  struct FreeHeader {
    void operator()(gguf_context* p) const;
  };

  std::string path_;
  std::unique_ptr<gguf_context, FreeHeader> header_;
  std::unique_ptr<std::byte, Unmap> bytes_;
};

}  // namespace m1
