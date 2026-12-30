#include "gguf_file.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <stdexcept>

#include "ggml.h"
#include "gguf.h"

namespace m1 {

namespace {

int64_t find_key(const gguf_context* header, const std::string& key, gguf_type type) {
  const int64_t id = gguf_find_key(header, key.c_str());
  if (id < 0) throw std::runtime_error("model file has no entry " + key);
  if (gguf_get_kv_type(header, id) != type)
    throw std::runtime_error("unexpected type for entry " + key);
  return id;
}

}  // namespace

void GgufFile::Unmap::operator()(std::byte* p) const { munmap(p, size); }
void GgufFile::FreeHeader::operator()(gguf_context* p) const { gguf_free(p); }

GgufFile::GgufFile(const std::string& path)
    : path_(path),
      header_(gguf_init_from_file(path.c_str(), {/*no_alloc=*/true, /*ctx=*/nullptr})),
      bytes_(nullptr, Unmap{0}) {
  if (!header_) throw std::runtime_error("cannot read GGUF file " + path);

  const int fd = open(path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("cannot open " + path);
  struct stat info {};
  void* map = MAP_FAILED;
  if (fstat(fd, &info) == 0)
    map = mmap(nullptr, static_cast<size_t>(info.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);  // the mapping stays valid without the descriptor
  if (map == MAP_FAILED) throw std::runtime_error("cannot map " + path);
  bytes_ = {static_cast<std::byte*>(map), Unmap{static_cast<size_t>(info.st_size)}};
}

bool GgufFile::has_tensor(const std::string& name) const {
  return gguf_find_tensor(header_.get(), name.c_str()) >= 0;
}

int GgufFile::integer(const std::string& key) const {
  return static_cast<int>(
      gguf_get_val_u32(header_.get(), find_key(header_.get(), key, GGUF_TYPE_UINT32)));
}

float GgufFile::real(const std::string& key) const {
  return gguf_get_val_f32(header_.get(), find_key(header_.get(), key, GGUF_TYPE_FLOAT32));
}

std::string GgufFile::text(const std::string& key) const {
  return gguf_get_val_str(header_.get(), find_key(header_.get(), key, GGUF_TYPE_STRING));
}

int GgufFile::array_size(const std::string& key) const {
  return static_cast<int>(
      gguf_get_arr_n(header_.get(), find_key(header_.get(), key, GGUF_TYPE_ARRAY)));
}

Matrix GgufFile::tensor(const std::string& name, int rows, int cols) const {
  const gguf_context* h = header_.get();
  const int64_t id = gguf_find_tensor(h, name.c_str());
  if (id < 0) throw std::runtime_error("model file has no tensor " + name);
  if (gguf_get_tensor_type(h, id) != GGML_TYPE_F32)
    throw std::runtime_error(name + " is not F32; convert the model with --outtype f32");

  // GGUF lists the dimension that is contiguous in memory first.
  const int64_t* shape = gguf_get_tensor_ne(h, id);
  if (shape[0] != cols || shape[1] != rows || shape[2] != 1 || shape[3] != 1)
    throw std::runtime_error("unexpected shape for tensor " + name);

  const size_t offset = gguf_get_data_offset(h) + gguf_get_tensor_offset(h, id);
  const size_t size = gguf_get_tensor_size(h, id);
  const size_t file_size = bytes_.get_deleter().size;
  if (offset > file_size || size > file_size - offset)
    throw std::runtime_error("model file is truncated at tensor " + name);
  return {reinterpret_cast<const float*>(bytes_.get() + offset), rows, cols};
}

}  // namespace m1
