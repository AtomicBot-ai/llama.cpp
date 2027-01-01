#include "river1.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "ds4_engram_io.hpp"
#include <nlohmann/json.hpp>

#include <fstream>
#include <iostream>
#include <string>

using json = nlohmann::json;

namespace {

using namespace river1;

void require(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

json lookup(const char * asset, const json & tokens) {
    const auto config = json::parse(std::ifstream(asset));
    require(config.at("hash_algorithm") == "splitmix64-multiplicative-xor-v1" &&
            config.at("heads") == 8 && config.at("max_ngram") == 4, "unsupported Engram layout");
    std::array<uint32_t, 4> grams;
    grams.fill(config.at("pad_compressed_id").get<uint32_t>());
    for (size_t i = 0; i < std::min(tokens.size(), grams.size()); ++i) {
        grams[i] = config.at("token_map").at(tokens.at(tokens.size()-1-i).get<size_t>()).get<uint32_t>();
    }
    json result = json::array();
    require(config.at("layers").size() == 2, "expected two Engram layers");
    for (const auto & layer : config.at("layers")) {
        const int id = layer.at("layer");
        require(id == (result.empty() ? 1 : 30), "unexpected Engram layer");
        engram_layout t{
            layer.at("multipliers").get<std::array<uint64_t, 4>>(),
            layer.at("offsets").get<std::array<uint64_t, 24>>(),
            layer.at("primes").get<std::array<uint64_t, 24>>(),
            id == 1 ? 733337300ULL : 733351712ULL,
        };
        result.push_back(t.addresses(grams));
    }
    return result;
}

// BF16 tables are separate raw files with 160 columns per row.
void gather(const json & rows, const char * first, const char * second, const char * output) {
    constexpr uint32_t width = 160 * sizeof(uint16_t);
    require(rows.size() == 2, "expected two Engram tables");
    std::array<uint8_t, 48 * width> data;
    maya::ds4::EgBatch batch;
    for (int i = 0; i < 2; ++i) {
        for (const auto & id : rows.at(i)) {
            const size_t dst = batch.reads.size() * width;
            batch.reads.push_back({i, id.get<uint64_t>() * width, width, data.data() + dst});
        }
    }
    maya::ds4::EgReader reader;
    reader.start({first, second}, 4);
    reader.submit(batch);
    reader.wait(batch);
    require(std::all_of(batch.ok.begin(), batch.ok.end(), [](uint8_t ok) { return ok == 1; }),
            "short or failed Maya Engram read");
    std::ofstream out(output, std::ios::binary);
    out.write(reinterpret_cast<const char *>(data.data()), data.size());
    out.close();
    require(out.good(), "Engram write failed");
}

// The two IQ4_NL shards cover one table. Validate both before queueing reads.
void gather_iq4(const json & rows, int layer, const char * first, const char * second, const char * output) {
    constexpr uint32_t width = 90;
    const auto & ids = rows.at(layer == 1 ? 0 : 1);
    const uint64_t count = layer == 1 ? 733337300ULL : 733351712ULL;
    std::array<uint8_t, 24 * width> data;
    maya::ds4::EgBatch batch;
    uint64_t start = 0;
    for (int file = 0; file < 2; ++file) {
        gguf_context_ptr meta(gguf_init_from_file(file == 0 ? first : second, {true, nullptr}));
        auto * g = meta.get();
        require(g && gguf_get_n_tensors(g) == 1, "bad Engram shard");
        const auto key = gguf_find_key(g, "river1.first_row");
        require(key >= 0 && gguf_get_kv_type(g, key) == GGUF_TYPE_UINT64 &&
                gguf_get_val_u64(g, key) == start, "bad Engram row offset");
        const auto name = "blk." + std::to_string(layer) + ".engram.table." + std::to_string(file);
        require(gguf_get_tensor_name(g, 0) == name && gguf_get_tensor_type(g, 0) == GGML_TYPE_IQ4_NL,
                "unexpected Engram tensor");
        const auto * ne = gguf_get_tensor_ne(g, 0);
        require(ne[0] == 160 && ne[1] > 0 && uint64_t(ne[1]) <= count - start &&
                ne[2] == 1 && ne[3] == 1, "bad Engram shape");
        const uint64_t base = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, 0);
        for (size_t j = 0; j < ids.size(); ++j) {
            const uint64_t id = ids.at(j);
            if (id >= start && id - start < uint64_t(ne[1])) {
                batch.reads.push_back({file, base + (id - start) * width, width, data.data() + j * width});
            }
        }
        start += ne[1];
    }
    require(start == count && batch.reads.size() == 24, "incomplete Engram shards");
    maya::ds4::EgReader reader;
    reader.start({first, second}, 4);
    reader.submit(batch);
    reader.wait(batch);
    require(std::all_of(batch.ok.begin(), batch.ok.end(), [](uint8_t ok) { return ok == 1; }),
            "short or failed IQ4_NL read");
    std::array<float, 24 * 160> values;
    ggml_get_type_traits(GGML_TYPE_IQ4_NL)->to_float(data.data(), values.data(), values.size());
    std::ofstream out(output, std::ios::binary);
    out.write(reinterpret_cast<const char *>(values.data()), sizeof(values));
    out.close();
    require(out.good(), "IQ4_NL output write failed");
}

struct projections {
    ggml_tensor * gate;
    ggml_tensor * up;
    ggml_tensor * down;
    size_t bytes;
};

// The pilot stores either a full MoE layer or a sorted subset of the original expert ids.
projections load(ggml_context * ctx, const char * path, const routing & r, int layer) {
    gguf_context_ptr meta(gguf_init_from_file(path, {true, nullptr}));
    auto * g = meta.get();
    require(g, "cannot read GGUF");
    const auto key = gguf_find_key(g, "river1.expert_ids");
    require(key >= 0 && gguf_get_kv_type(g, key) == GGUF_TYPE_ARRAY &&
            gguf_get_arr_type(g, key) == GGUF_TYPE_INT32, "missing expert map");
    const auto count = gguf_get_arr_n(g, key);
    require(count >= top_k && count <= experts, "invalid expert count");
    const auto * map = static_cast<const int32_t *>(gguf_get_arr_data(g, key));
    require(map[0] >= 0 && map[count-1] < experts && std::is_sorted(map, map + count) &&
            std::adjacent_find(map, map + count) == map + count, "invalid expert map");

    maya::ds4::EgBatch batch;
    size_t bytes = 0;
    auto schedule = [&](const char * name, int in, int out) {
        const auto full = "blk." + std::to_string(layer) + "." + name;
        const auto tensor = gguf_find_tensor(g, full.c_str());
        require(tensor >= 0, "missing expert tensor");
        const auto type = gguf_get_tensor_type(g, tensor);
        require(type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M || type == GGML_TYPE_IQ2_XXS,
                "unexpected expert type");
        const auto * ne = gguf_get_tensor_ne(g, tensor);
        require(ne[0] == in && ne[1] == out && ne[2] == (int64_t) count && ne[3] == 1, "wrong expert shape");
        auto * w = ggml_new_tensor_3d(ctx, type, in, out, top_k);
        const size_t stride = w->nb[2];
        const uint64_t base = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, tensor);
        for (int i = 0; i < top_k; ++i) {
            const auto * it = std::lower_bound(map, map + count, r.ids[i]);
            require(it != map + count && *it == r.ids[i], "requested expert missing from file");
            batch.reads.push_back({0, base + (it - map) * stride, (uint32_t) stride,
                                   static_cast<uint8_t *>(w->data) + i * stride});
            bytes += stride;
        }
        return w;
    };
    auto * gate = schedule("ffn_gate_exps.weight", latent, hidden);
    auto * up   = schedule("ffn_up_exps.weight", latent, hidden);
    auto * down = schedule("ffn_down_exps.weight", hidden, latent);
    maya::ds4::EgReader reader;
    reader.start({path}, 4);
    reader.submit(batch);
    reader.wait(batch);
    require(std::all_of(batch.ok.begin(), batch.ok.end(), [](uint8_t ok) { return ok == 1; }),
            "short or failed Maya expert read");
    return {gate, up, down, bytes};
}

ggml_tensor * compute(ggml_context * ctx, const projections & w, const routing & r, const float * x) {
    auto * slots = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, 1);
    auto * ids = static_cast<int32_t *>(slots->data);
    std::iota(ids, ids + top_k, 0);
    auto * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, latent, 1, 1);
    std::copy_n(x, latent, static_cast<float *>(input->data));
    auto * gate = ggml_mul_mat_id(ctx, w.gate, input, slots);
    auto * up   = ggml_mul_mat_id(ctx, w.up, input, slots);
    auto * act  = ggml_mul(ctx, ggml_silu(ctx, gate), up);
    auto * down = ggml_mul_mat_id(ctx, w.down, act, slots);
    auto * weights = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, top_k);
    std::copy_n(r.weights.data(), top_k, static_cast<float *>(weights->data));
    auto * weighted = ggml_mul(ctx, down, weights);
    auto * result = ggml_sum_rows(ctx, ggml_cont(ctx, ggml_transpose(ctx, weighted)));
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);
    require(ggml_graph_compute_with_ctx(ctx, graph, 8) == GGML_STATUS_SUCCESS, "ggml compute failed");
    return result;
}

} // namespace

int main(int argc, char ** argv) try {
    require(argc == 6 || argc == 9,
            "usage: llama-river1-replay LAYER.gguf INPUT.bin ENGRAM.json TOKENS.json OUTPUT.f32 [TABLE1 TABLE30 ROWS.bf16]");
    std::array<float, 2 * experts + latent> in;
    std::ifstream input(argv[2], std::ios::binary);
    require(input.read(reinterpret_cast<char *>(in.data()), sizeof(in)) && input.peek() == EOF, "invalid input size");
    const auto r = route(in.data(), in.data() + experts);
    const auto trace = json::parse(std::ifstream(argv[4]));
    const int layer = trace.value("layer", 0);
    require(0 <= layer && layer < 62, "invalid River layer");
    auto rows = lookup(argv[3], trace.at("tokens"));
    if (argc == 9) {
        if (trace.contains("iq4_layer")) {
            int id = trace.at("iq4_layer");
            require(id == 1 || id == 30, "invalid lookup layer");
            gather_iq4(rows, id, argv[6], argv[7], argv[8]);
        } else {
            gather(rows, argv[6], argv[7], argv[8]);
        }
    }
    ggml_cpu_init();
    ggml_context_ptr ctx(ggml_init({128u << 20, nullptr, false}));
    require(ctx != nullptr, "allocation failed");
    const auto w = load(ctx.get(), argv[1], r, layer);
    auto * y = compute(ctx.get(), w, r, in.data() + 2 * experts);
    require(ggml_nbytes(y) == latent * sizeof(float), "unexpected output size");
    const auto * values = static_cast<const float *>(y->data);
    require(std::all_of(values, values + latent, [](float v) { return std::isfinite(v); }), "nonfinite result");
    std::ofstream out(argv[5], std::ios::binary);
    out.write(static_cast<const char *>(y->data), ggml_nbytes(y));
    out.close();
    require(out.good(), "output write failed");
    std::cout << json{{"ids", r.ids}, {"weights", r.weights}, {"rows", rows}, {"bytes", w.bytes}} << '\n';
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
