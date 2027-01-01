#pragma once

#include "graph.h"
#include "ds4_engram_io.hpp"

#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace river1 {

using vec = std::vector<float>;
using path = std::filesystem::path;

inline void check(bool valid, const std::string & error) {
    if (!valid) {
        throw std::runtime_error(error);
    }
}

// Keep the original components usable. Never mix them with a partial packed set.
struct fileset {
    path root;
    bool packed = false;
    bool small = false;
    bool numbered = false;

    // Hub order is one-based. Dense and expert banks alternate between
    // the embedding and the four Engram halves, followed by the readout.
    path shard(int n) const {
        const auto id = std::to_string(n);
        return root / ("River-1-Base-Maya-Mixed-IQ1_S-" + std::string(5 - id.size(), '0') + id + "-of-00130.gguf");
    }

    path part(int i) const {
        return root / ("River-1-Base-IQ1_S-IQ2_XXS-IQ4_NL-0000" + std::to_string(i + 1) + "-of-00004.gguf");
    }

    path small_part(int i) const {
        const auto id = std::to_string(i + 1);
        return root / ("River-1-Base-IQ1_S-IQ2_XXS-BF16-" + std::string(5 - id.size(), '0') + id + "-of-00011.gguf");
    }

    explicit fileset(const path & dir) : root(dir) {
        int present = 0;
        for (int i = 0; i < 4; ++i) {
            present += std::filesystem::is_regular_file(part(i));
        }
        check(present == 0 || present == 4, "incomplete four-part River-1 set");
        packed = present == 4;
        int weights = 0;
        for (int i = 0; i < 11; ++i) {
            weights += std::filesystem::is_regular_file(small_part(i));
        }
        check(weights == 0 || weights == 11, "incomplete eleven-part River-1 weights");
        small = weights == 11;
        int parts = 0;
        for (int n = 1; n <= 130; ++n) {
            parts += std::filesystem::is_regular_file(shard(n));
        }
        check(parts == 0 || parts == 130, "incomplete numbered River-1 set");
        numbered = parts == 130;
        check(int(small) + int(packed) + int(numbered) <= 1, "use a separate directory for each River-1 layout");
    }

    path block(int i) const {
        return part(i < 16 ? 0 : i < 32 ? 1 : i < 47 ? 2 : 3);
    }

    path dense_file(int i) const {
        if (numbered) { return shard(2 + 2*i); }
        if (small) {
            static constexpr std::array<int, 10> ends = {1, 5, 9, 14, 18, 23, 27, 40, 51, 60};
            return small_part(int(std::upper_bound(ends.begin(), ends.end(), i) - ends.begin()));
        }
        return packed ? block(i) : root / "banks" / ("River-1-Base-blk" + std::to_string(i) + "-dense-BF16.gguf");
    }

    path bank_file(int i) const {
        if (numbered) { return shard(3 + 2*i); }
        if (small) {
            return small_part(i < 42 ? i / 6 : 7 + (i - 42) / 5);
        }
        if (packed) { return block(i); }
        const auto dir = root / (i == 0 ? "layer0" : "banks");
        const auto base = "River-1-Base-blk" + std::to_string(i);
        const auto mixed = dir / (base + "-IQ1_S-IQ2_XXS.gguf");
        return std::filesystem::exists(mixed) ? mixed : dir / (base + "-IQ1_S.gguf");
    }

    path endpoint(bool output) const {
        if (numbered) { return shard(output ? 130 : 1); }
        if (small) { return small_part(output ? 10 : 0); }
        if (packed) { return part(output ? 3 : 0); }
        return root / "banks" / (output ? "River-1-Base-readout-BF16.gguf" : "River-1-Base-embedding-BF16.gguf");
    }
};

inline int register_file(std::vector<std::string> & paths, const path & file) {
    const auto name = file.string();
    const auto it = std::find(paths.begin(), paths.end(), name);
    if (it != paths.end()) { return int(it - paths.begin()); }
    paths.push_back(name);
    return int(paths.size()) - 1;
}

struct region {
    int file;
    uint64_t base;
    ggml_type type;
    size_t stride;
};

struct component {
    const path name;
    gguf_context_ptr meta;
    gguf_context * g;
    uint64_t bytes;

    explicit component(const path & file) : name(file),
        meta(gguf_init_from_file(file.string().c_str(), {true, nullptr})), g(meta.get()),
        bytes(std::filesystem::file_size(file)) {
        check(g != nullptr, "invalid GGUF " + file.string());
    }

    region tensor(const std::string & key, int64_t cols, int64_t rows, int planes = 1, int file = -1) const {
        auto id = gguf_find_tensor(g, key.c_str());
        check(id >= 0, "missing " + key + " in " + name.string());
        auto ne = gguf_get_tensor_ne(g, id);
        check(ne[0] == cols && ne[1] == rows && ne[2] == planes && ne[3] == 1, "wrong shape for " + key);
        auto type = gguf_get_tensor_type(g, id);
        const uint64_t start = gguf_get_data_offset(g), off = gguf_get_tensor_offset(g, id);
        check(start <= bytes && off <= bytes - start && gguf_get_tensor_size(g, id) <= bytes - start - off,
              "truncated " + key);
        return {file, start + off, type, ggml_row_size(type, cols) * rows};
    }
};

template<typename T>
void transpose(const T * src, T * dst, int rows, int cols) {
    constexpr int tile = 32;
    for (int i = 0; i < rows; i += tile) {
        for (int j = 0; j < cols; j += tile) {
            for (int y = i; y < std::min(rows, i + tile); ++y) {
                for (int x = j; x < std::min(cols, j + tile); ++x) {
                    dst[size_t(x) * rows + y] = src[size_t(y) * cols + x];
                }
            }
        }
    }
}

// Dense files preserve HF orientation. Transpose each [in, out] matrix once,
// in bounded strips, then keep the ggml weights resident across decode steps.
class dense {
    component source;
    std::ifstream input;
    ggml_context_ptr descriptors{ggml_init({1 << 20, nullptr, true})};
    std::map<std::string, std::vector<uint8_t>> storage;
    std::map<std::string, ggml_tensor *> matrices;
    std::map<std::string, vec> vectors;

    void read(uint64_t off, void * dst, size_t size) {
        input.seekg(off);
        check(bool(input.read(static_cast<char *>(dst), size)), "read failed " + source.name.string());
    }

    template<typename T>
    void load_transposed(const region & w, T * dst, int in, int out) {
        constexpr int strip = 128;
        std::vector<T> buf(size_t(strip) * out);
        std::vector<T> tmp(buf.size());
        for (int row = 0; row < in; row += strip) {
            int n = std::min(strip, in - row);
            read(w.base + size_t(row) * out * sizeof(T), buf.data(), size_t(n) * out * sizeof(T));
            transpose(buf.data(), tmp.data(), n, out);
            for (int col = 0; col < out; ++col) {
                std::copy_n(tmp.data() + size_t(col) * n, n, dst + size_t(col) * in + row);
            }
        }
    }

public:
    explicit dense(const path & file) : source(file), input(file, std::ios::binary) {}

    ggml_tensor * matrix(const std::string & key, int in, int out, bool native = false) {
        auto & t = matrices[key];
        if (!t) {
            auto w = source.tensor(key, native ? in : out, native ? out : in);
            check(w.type == GGML_TYPE_BF16 || w.type == GGML_TYPE_F32, "invalid dense type " + key);
            auto & buf = storage[key];
            buf.resize(w.stride);
            if (native) {
                read(w.base, buf.data(), buf.size());
            } else if (w.type == GGML_TYPE_BF16) {
                load_transposed(w, reinterpret_cast<ggml_bf16_t *>(buf.data()), in, out);
            } else {
                load_transposed(w, reinterpret_cast<float *>(buf.data()), in, out);
            }
            t = ggml_new_tensor_2d(descriptors.get(), w.type, in, out);
            t->data = buf.data();
            ggml_set_name(t, key.c_str());
        }
        check(t->ne[0] == in && t->ne[1] == out, "inconsistent use of " + key);
        return t;
    }

    const vec & values(const std::string & key, int n, int rows = 1) {
        auto & v = vectors[key];
        if (v.empty()) {
            auto w = source.tensor(key, n, rows);
            v.resize(size_t(n) * rows);
            if (w.type == GGML_TYPE_BF16) {
                std::vector<ggml_bf16_t> buf(v.size());
                read(w.base, buf.data(), w.stride);
                ggml_bf16_to_fp32_row(buf.data(), v.data(), v.size());
            } else {
                check(w.type == GGML_TYPE_F32, "invalid vector type " + key);
                read(w.base, v.data(), w.stride);
            }
        }
        check(v.size() == size_t(n) * rows, "inconsistent size for " + key);
        return v;
    }

    vec embed(int id, int vocab, int width) {
        auto w = source.tensor("token_embed", width, vocab);
        check(w.type == GGML_TYPE_BF16, "expected BF16 embeddings");
        std::vector<ggml_bf16_t> row(width);
        read(w.base + size_t(id) * width * 2, row.data(), width * 2);
        vec result(width);
        ggml_bf16_to_fp32_row(row.data(), result.data(), width);
        return result;
    }
};

// Keep the destination live until the last read completes, including on
// exceptions in the graph being computed while Maya is reading.
class transfer {
    maya::ds4::EgReader & reader;
    maya::ds4::EgBatch batch;
    bool pending = false;
    std::vector<uint8_t> owned;
    uint8_t * data;
    size_t length;
    size_t used = 0;

public:
    transfer(maya::ds4::EgReader & io, size_t size) : reader(io), owned(size), data(owned.data()), length(size) {}
    transfer(maya::ds4::EgReader & io, size_t size, std::vector<uint8_t> & scratch) :
        reader(io), data(scratch.data()), length(size) {
        check(size <= scratch.size(), "expert staging buffer too small");
    }
    ~transfer() { if (pending) { reader.wait(batch); } }

    void queue(const region & w, uint64_t index, size_t count) {
        check(count <= UINT32_MAX && count <= length - used, "bad Maya read size");
        batch.reads.push_back({w.file, w.base + index * count, uint32_t(count), data + used});
        used += count;
    }

    void start() {
        check(!pending && used == length, "incomplete Maya request");
        reader.submit(batch);
        pending = true;
    }

    void finish() {
        reader.wait(batch);
        pending = false;
        check(std::all_of(batch.ok.begin(), batch.ok.end(), [](uint8_t ok) { return ok == 1; }),
              "short or failed Maya read");
    }

    uint8_t * ptr() { return data; }
    size_t size() const { return length; }
};

struct bank {
    std::array<region, 3> weights;
    size_t bytes = 0;

    bank(const path & file, int layer, int in, int mid, std::vector<std::string> & paths) {
        component c(file);
        auto * g = c.g;
        const auto key = gguf_find_key(g, "river1.expert_ids");
        check(key >= 0 && gguf_get_kv_type(g, key) == GGUF_TYPE_ARRAY &&
              gguf_get_arr_type(g, key) == GGUF_TYPE_INT32 && gguf_get_arr_n(g, key) == experts,
              "expected a complete expert bank " + file.string());
        const auto * ids = static_cast<const int32_t *>(gguf_get_arr_data(g, key));
        for (int j = 0; j < experts; ++j) {
            check(ids[j] == j, "incorrect expert order");
        }
        const char * names[] = {"gate", "up", "down"};
        const int file_id = register_file(paths, file);
        for (int j = 0; j < 3; ++j) {
            const auto name = "blk." + std::to_string(layer) + ".ffn_" + names[j] + "_exps.weight";
            region & w = weights[j];
            w = c.tensor(name, j == 2 ? mid : in, j == 2 ? in : mid, experts, file_id);
            check(w.type == GGML_TYPE_IQ1_S || w.type == GGML_TYPE_IQ1_M || w.type == GGML_TYPE_IQ2_XXS ||
                  (w.type == GGML_TYPE_BF16 && in <= 256 && mid <= 256), "unsupported expert encoding");
            bytes += top_k * w.stride;
        }
    }

    void submit(transfer & tx, const routing & r) const {
        for (const auto & w : weights) {
            for (int32_t id : r.ids) {
                tx.queue(w, id, w.stride);
            }
        }
        tx.start();
    }
};

struct table {
    engram_layout layout;
    region parts[2];
    uint64_t split = 0;
    static constexpr int width = 160;
    static constexpr int row_bytes = 90;

    table(const fileset & files, int layer, engram_layout layout, std::vector<std::string> & paths) : layout(layout) {
        const auto name = "River-1-Base-Engram-" + std::to_string(layer) + "-";
        check(!(files.packed || files.numbered) || layer == 1 || layer == 30, "unexpected packed Engram layer");
        for (int i = 0; i < 2; ++i) {
            const int index = (layer == 1 ? 0 : 2) + i;
            const path file = files.numbered ? files.shard(126 + index) : files.packed ? files.part(index) :
                files.root / "banks" / (name + std::to_string(i) + "-IQ4_NL.gguf");
            component c(file);
            const auto key = gguf_find_key(c.g, "river1.first_row");
            check(key >= 0 && gguf_get_kv_type(c.g, key) == GGUF_TYPE_UINT64 &&
                  gguf_get_val_u64(c.g, key) == split && (files.packed || gguf_get_n_tensors(c.g) == 1), "bad Engram offset");
            const auto tensor = "blk." + std::to_string(layer) + ".engram.table." + std::to_string(i);
            const auto id = gguf_find_tensor(c.g, tensor.c_str());
            check(id >= 0, "missing " + tensor);
            const auto rows = gguf_get_tensor_ne(c.g, id)[1];
            check(rows > 0 && uint64_t(rows) <= layout.rows - split, "invalid Engram rows");
            auto t = c.tensor(tensor, width, rows, 1, register_file(paths, file));
            check(t.type == GGML_TYPE_IQ4_NL, "expected IQ4_NL table");
            parts[i] = t;
            if (i == 0) {
                split = rows;
            } else {
                check(split + rows == layout.rows, "incomplete table");
            }
        }
    }

    void submit(transfer & tx, const std::array<uint32_t, 4> & grams) const {
        for (auto id : layout.addresses(grams)) {
            tx.queue(parts[id >= split], id >= split ? id - split : id, row_bytes);
        }
        tx.start();
    }
};

} // namespace river1
