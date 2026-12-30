#include "tokenizer.hpp"

#include <cstdio>
#include <stdexcept>

#include "llama.h"

namespace m1 {

void Tokenizer::FreeModel::operator()(llama_model* p) const { llama_model_free(p); }

Tokenizer::Tokenizer(const std::string& gguf_path) {
  llama_log_set(
      [](ggml_log_level level, const char* message, void*) {
        if (level == GGML_LOG_LEVEL_ERROR) std::fputs(message, stderr);
      },
      nullptr);
  llama_model_params params = llama_model_default_params();
  params.vocab_only = true;  // no weights: running the model is this project's job
  model_.reset(llama_model_load_from_file(gguf_path.c_str(), params));
  if (!model_) throw std::runtime_error("cannot load the vocabulary from " + gguf_path);
  vocab_ = llama_model_get_vocab(model_.get());
}

std::vector<int> Tokenizer::encode(const std::string& text) const {
  // Every token covers at least one byte, so this is always enough room.
  std::vector<int> tokens(text.size() + 1);
  const int count = llama_tokenize(vocab_, text.data(), static_cast<int>(text.size()),
                                   tokens.data(), static_cast<int>(tokens.size()),
                                   /*add_special=*/false, /*parse_special=*/true);
  if (count < 0) throw std::runtime_error("cannot tokenize the prompt");
  tokens.resize(static_cast<size_t>(count));
  return tokens;
}

std::string Tokenizer::decode(int token) const {
  std::string piece(256, '\0');
  int size = llama_token_to_piece(vocab_, token, piece.data(), static_cast<int>(piece.size()),
                                  /*lstrip=*/0, /*special=*/true);
  if (size < 0) {  // too small: the negated result is the size needed
    piece.resize(static_cast<size_t>(-size));
    size = llama_token_to_piece(vocab_, token, piece.data(), static_cast<int>(piece.size()), 0,
                                true);
  }
  piece.resize(static_cast<size_t>(size));
  return piece;
}

bool Tokenizer::ends_text(int token) const { return llama_vocab_is_eog(vocab_, token); }

}  // namespace m1
