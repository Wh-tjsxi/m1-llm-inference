// Text <-> token ids, using the vocabulary stored in the model file. The byte
// pair encoding itself is llama.cpp's.
#pragma once

#include <memory>
#include <string>
#include <vector>

struct llama_model;
struct llama_vocab;

namespace m1 {

class Tokenizer {
 public:
  explicit Tokenizer(const std::string& gguf_path);

  std::vector<int> encode(const std::string& text) const;
  // May be part of a UTF-8 character; print the pieces in order.
  std::string decode(int token) const;
  bool ends_text(int token) const;

 private:
  struct FreeModel {
    void operator()(llama_model* p) const;
  };
  std::unique_ptr<llama_model, FreeModel> model_;
  const llama_vocab* vocab_ = nullptr;
};

}  // namespace m1
