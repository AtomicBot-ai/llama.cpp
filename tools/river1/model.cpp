#include "model.h"
#include "storage.h"

#include <nlohmann/json.hpp>
#include <deque>

namespace river1 {
namespace {

using json = nlohmann::json;

struct config {
    int width, vocab, layers, rank, latent_dim, intermediate, shared, heads, hd, rotary;
    int local_kv, global_kv, mla, window, max_ctx, eos;
    std::map<int, engram_layout> tables;
    std::vector<uint32_t> token_map;
    uint32_t pad;

    explicit config(const path & meta) {
        auto cfg = json::parse(std::ifstream(meta / "config.json"));
        auto dim = [&](const char * name, int maximum) {
            int v = cfg.at(name);
            check(v > 0 && v <= maximum, std::string("invalid ") + name);
            return v;
        };
        width        = dim("hidden_size", 8192);
        vocab        = dim("vocab_size", 128256);
        layers       = dim("num_hidden_layers", 62);
        rank         = dim("gated_norm_rank", 128);
        latent_dim   = dim("latent_dim", 4096);
        intermediate = dim("expert_intermediate_size", 2048);
        shared       = dim("shared_expert_intermediate_size", 4096);
        heads        = dim("num_attention_heads", 64);
        hd           = dim("head_dim", 128);
        rotary       = dim("rotary_dim", hd);
        local_kv     = dim("local_kv_heads", heads);
        global_kv    = dim("global_mla_kv_heads", heads);
        mla          = dim("global_mla_latent_dim", 512);
        window       = dim("sliding_window", 2048);
        max_ctx      = dim("max_position_embeddings", 1048576);
        eos          = cfg.at("eos_token_id");
        check(cfg.at("model_type") == "river_1" && width == heads * hd && rotary % 2 == 0 &&
              heads % local_kv == 0 && heads % global_kv == 0 && cfg.at("global_kv_heads") <= local_kv &&
              cfg.at("global_mla_head_dim") == hd && cfg.at("global_every") == 4 &&
              cfg.at("global_mla_projected") == true && cfg.at("final_layer_global") == true &&
              cfg.at("rope_on_global_layers") == false && cfg.at("rotary_pairs") == "adjacent" &&
              cfg.at("rope_theta") == 10000.0 && cfg.at("qk_mult") == 1.3 &&
              cfg.at("global_ssmax") == true && cfg.at("global_ssmax_clipped") == true &&
              cfg.at("num_experts") == experts && cfg.at("num_experts_per_token") == top_k &&
              cfg.at("router_fp32_first_layers") == 1 && cfg.at("router_combine_sum") == 2.5 &&
              cfg.at("router_combine_eps") == 1e-9 && cfg.at("dense_layers") == 0 &&
              cfg.at("num_shared_experts") == 2 && cfg.at("mhc_streams") == 4 &&
              cfg.at("mhc_sinkhorn_iters") == 20 && cfg.at("mhc_pre_simplex") == true &&
              cfg.at("mhc_post_softcap") == 3.0 && cfg.at("mhc_eps") == 1e-6 &&
              cfg.at("layer_norm_eps") == 1e-5 && cfg.at("qk_norm_eps") == 1e-6 &&
              cfg.at("exclusive_self_attention_eps") == 1e-6 && cfg.at("short_conv_kernel") == 4 &&
              cfg.at("engram_config").at("dim") == table::width, "unsupported River-1 geometry or numerics");

        const auto asset = json::parse(std::ifstream(meta / "engram.json"));
        check(asset.at("hash_algorithm") == "splitmix64-multiplicative-xor-v1" &&
              asset.at("heads") == 8 && asset.at("max_ngram") == 4, "unsupported Engram hash");
        token_map = asset.at("token_map").get<std::vector<uint32_t>>();
        pad = asset.at("pad_compressed_id");
        check(token_map.size() >= size_t(vocab), "short Engram token map");
        check(eos >= 0 && eos < vocab, "invalid EOS");
        check(cfg.at("numerical_contract").at("engram_gate_smooth") == true &&
              cfg.at("gated_norm_sites") == json::array({"embedding", "attention", "mlp", "readout"}),
              "unsupported gate configuration");
        auto & eg = cfg.at("engram_config");
        for (const auto & spec : asset.at("layers")) {
            int i = spec.at("layer");
            check(i >= 0 && i < layers && !tables.count(i), "invalid Engram layer");
            tables[i] = {spec.at("multipliers").get<std::array<uint64_t, 4>>(),
                         spec.at("offsets").get<std::array<uint64_t, 24>>(),
                         spec.at("primes").get<std::array<uint64_t, 24>>(),
                         eg.at("table_rows").at(std::to_string(i)).get<uint64_t>()};
            tables[i].addresses({0, 0, 0, 0});
        }
        check(eg.at("layers").size() == tables.size(), "inconsistent Engram config");
        for (int i : eg.at("layers")) {
            check(tables.count(i), "missing Engram layer");
        }
    }

    bool global(int i) const { return (i+1) % 4 == 0 || i+1 == layers; }
};

float bf(float x) { return ggml_bf16_to_fp32(ggml_fp32_to_bf16(x)); }
float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

float inv_rms(const float * v, int n, float eps) {
    double sum = 0;
    for (int j = 0; j < n; ++j) {
        sum += v[j] * v[j];
    }
    return 1.0f / std::sqrt(float(sum / n) + eps);
}

void softmax4(float * x) {
    float max = *std::max_element(x, x + 4), total = 0;
    for (int i = 0; i < 4; ++i) {
        total += x[i] = std::exp(x[i] - max);
    }
    for (int i = 0; i < 4; ++i) {
        x[i] /= total;
    }
}

// Decode is split at data-dependent I/O and persistent state updates. One
// scratch arena and CPU pool serve all ggml subgraphs in a session.
class graph {
    int threads;
    std::unique_ptr<ggml_threadpool, decltype(&ggml_threadpool_free)> pool{nullptr, ggml_threadpool_free};
    ggml_context_ptr arena;
    size_t reserved = 0;
    std::vector<uint8_t> work;
public:
    // Only one routed batch is live at a time. Avoid touching 5 GB of
    // zero-filled allocations before the same bytes arrive through Maya.
    std::vector<uint8_t> staging;

    explicit graph(int count) : threads(count) {
        check(count >= 1 && count <= 128, "invalid thread count");
        ggml_cpu_init();
        auto params = ggml_threadpool_params_default(count);
        params.poll = 0;
        pool.reset(ggml_threadpool_new(&params));
        check(bool(pool), "threadpool creation failed");
    }

    ggml_context * begin(size_t extra = 0) {
        size_t needed = (16u << 20) + extra;
        if (needed > reserved) {
            arena.reset(ggml_init({needed, nullptr, false}));
            check(bool(arena), "graph allocation failed");
            reserved = needed;
        }
        ggml_reset(arena.get());
        return arena.get();
    }

    ggml_tensor * bind(void * data, ggml_type type, int x, int y = 1, int z = 1) {
        ggml_set_no_alloc(arena.get(), true);
        auto * t = ggml_new_tensor_3d(arena.get(), type, x, y, z);
        ggml_set_no_alloc(arena.get(), false);
        t->data = data;
        return t;
    }

    ggml_tensor * input(const vec & x) {
        auto * t = ggml_new_tensor_1d(arena.get(), GGML_TYPE_F32, x.size());
        std::copy(x.begin(), x.end(), static_cast<float *>(t->data));
        return t;
    }

    vec run(ggml_tensor * out, bool round = true) {
        auto * g = ggml_new_graph(arena.get());
        ggml_build_forward_expand(g, out);
        auto plan = ggml_graph_plan(g, threads, pool.get());
        work.resize(plan.work_size);
        plan.work_data = work.data();
        check(ggml_graph_compute(g, &plan) == GGML_STATUS_SUCCESS, "ggml graph failed");
        check(out->type == GGML_TYPE_F32 && ggml_is_contiguous(out), "unexpected graph output");
        auto * data = static_cast<float *>(out->data);
        vec result(data, data + ggml_nelements(out));
        if (round) {
            for (float & v : result) { v = bf(v); }
        }
        return result;
    }

    vec linear(dense & w, const std::string & key, const vec & x, int out, bool round = true, bool native = false) {
        auto * t = w.matrix(key, int(x.size()), out, native);
        // Keep the small FP32 mHC controllers and the first router independent
        // of the CPU backend's vector reduction order. Other weights are BF16.
        if (t->type == GGML_TYPE_F32 && !round) {
            vec values(out);
            const auto * a = static_cast<float *>(t->data);
            for (float & v : values) {
                double acc = 0;
                for (float u : x) { acc += double(u) * *a++; }
                v = float(acc);
            }
            return values;
        }
        auto * ctx = begin();
        return run(ggml_mul_mat(ctx, t, input(x)), round);
    }

    vec norm(dense & w, const std::string & name, const vec & x, int rank = 0) {
        int n = int(x.size());
        auto * ctx = begin();
        auto * scaled = ggml_mul(ctx, ggml_rms_norm(ctx, input(x), 1e-5f), input(w.values(name + "norm.weight", n)));
        if (!rank) { return run(scaled); }
        auto * y = round_bf16(ctx, scaled);
        auto * down = ggml_mul_mat(ctx, w.matrix(name + "gated_norm.w_down", n, rank), y);
        auto * act = round_bf16(ctx, ggml_silu(ctx, round_bf16(ctx, down)));
        auto * up = ggml_mul_mat(ctx, w.matrix(name + "gated_norm.w_up", rank, n), act);
        auto * gate = round_bf16(ctx, ggml_sigmoid(ctx, round_bf16(ctx, up)));
        return run(ggml_mul(ctx, y, gate));
    }

    vec shared(dense & w, const std::string & name, const vec & x, int mid) {
        auto * ctx = begin();
        int n = int(x.size());
        auto * h = input(x);
        auto * gate = round_bf16(ctx, ggml_mul_mat(ctx, w.matrix(name + "w_gate", n, mid), h));
        auto * up = round_bf16(ctx, ggml_mul_mat(ctx, w.matrix(name + "w_up", n, mid), h));
        auto * act = round_bf16(ctx, ggml_mul(ctx, round_bf16(ctx, ggml_silu(ctx, gate)), up));
        return run(ggml_mul_mat(ctx, w.matrix(name + "w_down", mid, n), act));
    }

    vec routed(const config & c, const bank & b, transfer & tx, const routing & r, const vec & x) {
        auto * ctx = begin();
        tx.finish();
        auto * p = tx.ptr();
        auto load = [&](int idx, int in, int out) {
            auto & w = b.weights[idx];
            auto * t = bind(p, w.type, in, out, top_k);
            p += top_k * w.stride;
            return t;
        };
        projections weights{load(0, c.latent_dim, c.intermediate), load(1, c.latent_dim, c.intermediate),
                            load(2, c.intermediate, c.latent_dim), tx.size()};
        return run(build_experts(ctx, weights, r, x.data()));
    }
};

struct mix {
    vec read;
    float post[4]{};
    float comb[4][4]{};

    mix(graph & g, dense & w, const std::string & p, const vec & x, bool final = false) : read(x.size()/4) {
        auto z = g.linear(w, p + "projection", x, final ? 4 : 24, false, true);
        float inv = inv_rms(x.data(), int(x.size()), 1e-5f);
        const auto & scale = w.values(p + "scale", final ? 1 : 3);
        const auto & bias = w.values(p + (final ? "bias" : "pre_bias"), 4);
        for (int i = 0; i < 4; ++i) {
            z[i] = z[i] * inv * scale[0] + bias[i];
        }
        softmax4(z.data());
        for (int i = 0; i < 4; ++i) {
            for (size_t j = 0; j < read.size(); ++j) {
                read[j] += z[i] * x[i * read.size() + j];
            }
        }
        for (float & a : read) { a = bf(a); }
        if (final) { return; }

        const auto & pb = w.values(p + "post_bias", 4);
        const auto & rb = w.values(p + "residual_bias", 4, 4);
        constexpr float eps = 1e-6f;
        for (int i = 0; i < 4; ++i) {
            float v = z[4+i] * inv * scale[1] + pb[i];
            float u = v * (1.0f / 3.0f);
            post[i] = 2 * sigmoid(v * (1.0f / std::sqrt(1 + u*u)));
            for (int j = 0; j < 4; ++j) {
                comb[i][j] = z[8+i*4+j] * inv * scale[2] + rb[i*4+j];
            }
            softmax4(comb[i]);
            for (float & a : comb[i]) { a += eps; }
        }
        // First row normalization was a softmax. Start Sinkhorn on columns.
        for (int it = 0; it < 20; ++it) {
            if (it) {
                for (auto & row : comb) {
                    float sum = std::accumulate(row, row + 4, 0.0f) + eps;
                    for (float & a : row) { a /= sum; }
                }
            }
            for (int j = 0; j < 4; ++j) {
                float sum = 0;
                for (const auto & row : comb) { sum += row[j]; }
                for (auto & row : comb) { row[j] /= sum + eps; }
            }
        }
    }

    vec apply(const vec & x, const vec & branch) const {
        vec result(x.size());
        for (int i = 0; i < 4; ++i) {
            for (size_t j = 0; j < branch.size(); ++j) {
                float y = 0;
                for (int k = 0; k < 4; ++k) { y = std::fma(comb[k][i], x[k * branch.size() + j], y); }
                result[i * branch.size() + j] = bf(y + post[i] * branch[j]);
            }
        }
        return result;
    }
};

struct convolution {
    std::deque<vec> history;
    vec step(dense & w, const std::string & name, vec x) {
        history.push_front(std::move(x));
        vec y(history.front().size());
        for (size_t lag = 0; lag < history.size(); ++lag) {
            const auto & tap = w.values(name + ".weight." + std::to_string(lag), int(y.size()));
            for (size_t j = 0; j < y.size(); ++j) { y[j] = bf(y[j] + bf(history[lag][j] * tap[j])); }
        }
        if (history.size() == 4) { history.pop_back(); }
        return y;
    }
};

void normalize_heads(vec & x, const config & c, int pos, bool global, bool query) {
    float scale = std::max(1.0f, std::pow((1 + (pos+1)/2048.0f) / 3, 0.1f));
    for (size_t i = 0; i < x.size(); i += c.hd) {
        auto * h = x.data() + i;
        float inv = inv_rms(h, c.hd, 1e-6f);
        for (int j = 0; j < c.hd; ++j) { h[j] = bf(h[j] * inv); }
        if (!global) {
            for (int j = 0; j < c.rotary; j += 2) {
                double angle = pos * std::pow(10000.0, -double(j) / c.rotary);
                float cs = float(std::cos(angle)), sn = float(std::sin(angle));
                float a = h[j], b = h[j+1];
                h[j] = bf(a*cs - b*sn);
                h[j+1] = bf(a*sn + b*cs);
            }
        }
        if (query) {
            for (int j = 0; j < c.hd; ++j) {
                h[j] = bf(h[j] * 1.3f);
                if (global) { h[j] = bf(h[j] * scale); }
            }
        }
    }
}

struct state {
    convolution kv, attn, mlp;
    vec keys, values;
    int capacity = 0, filled = 0;

    // K [channel, time, kv head], V [time, channel, kv head]. Keep each
    // reduction in causal order. Local layers compact in chunks rather than
    // moving an entire window per token or permuting the softmax summands.
    vec attend(graph & g, const config & c, int pos, bool global, vec & q, vec & k, const vec & v, const vec & gate) {
        normalize_heads(q, c, pos, global, true);
        normalize_heads(k, c, pos, global, false);
        const int hd = c.hd, nk = global ? c.global_kv : c.local_kv;
        const int limit = global ? c.max_ctx : c.window;
        const int length = std::min(pos + 1, limit);
        const int room = global ? limit : limit + std::max(1, limit / 8);
        if (filled == capacity && capacity < room) {
            int next = std::min(room, std::max(8, capacity * 2));
            vec ks(size_t(next)*hd*nk), vs(ks.size());
            if (capacity) {
                for (int i = 0; i < nk; ++i) {
                    std::copy_n(keys.data() + size_t(i)*capacity*hd, size_t(capacity)*hd, ks.data() + size_t(i)*next*hd);
                }
                for (int i = 0; i < nk*hd; ++i) {
                    std::copy_n(values.data() + size_t(i)*capacity, capacity, vs.data() + size_t(i)*next);
                }
            }
            capacity = next;
            keys.swap(ks);
            values.swap(vs);
        }
        if (filled == capacity) {
            const int keep = length - 1;
            for (int h = 0; h < nk; ++h) {
                auto * dst = keys.data() + size_t(h)*capacity*hd;
                std::memmove(dst, dst + (capacity-keep)*hd, size_t(keep)*hd*sizeof(float));
            }
            for (int i = 0; i < nk*hd; ++i) {
                auto * dst = values.data() + size_t(i)*capacity;
                std::memmove(dst, dst + capacity-keep, keep*sizeof(float));
            }
            filled = keep;
        }
        int slot = filled++;
        int start = filled - length;
        for (int h = 0; h < nk; ++h) {
            std::copy_n(k.data() + h*hd, hd, keys.data() + (size_t(h)*capacity + slot)*hd);
            for (int j = 0; j < hd; ++j) { values[size_t(h*hd+j)*capacity + slot] = v[h*hd+j]; }
        }
        auto * ctx = g.begin(size_t(length) * c.heads * 2 * sizeof(float));
        int group = c.heads / nk;
        auto * query = g.bind(q.data(), GGML_TYPE_F32, hd, group, nk);
        auto * key_buf = g.bind(keys.data(), GGML_TYPE_F32, hd, capacity, nk);
        auto * val_buf = g.bind(values.data(), GGML_TYPE_F32, capacity, hd, nk);
        auto * key = ggml_view_3d(ctx, key_buf, hd, length, nk, key_buf->nb[1], key_buf->nb[2], start*key_buf->nb[1]);
        auto * val = ggml_view_3d(ctx, val_buf, length, hd, nk, val_buf->nb[1], val_buf->nb[2], start*sizeof(float));
        auto * scores = ggml_mul_mat(ctx, key, query);
        auto * probs = ggml_soft_max_ext(ctx, scores, nullptr, 1.0f/std::sqrt(float(hd)), 0.0f);
        auto y = g.run(ggml_mul_mat(ctx, val, probs));
        for (int h = 0; h < c.heads; ++h) {
            const float * own = v.data() + (h/group)*hd;
            float * a = y.data() + h*hd;
            float dot = 0, sq = 0;
            for (int j = 0; j < hd; ++j) {
                dot += bf(a[j] * own[j]);
                sq += bf(own[j] * own[j]);
            }
            float along = bf(bf(dot) / bf(bf(sq) + 1e-6f));
            float gain = 2 * bf(sigmoid(gate[h]));
            for (int j = 0; j < hd; ++j) {
                a[j] = bf(bf(a[j] - bf(along * own[j])) * gain);
            }
        }
        return y;
    }
};

struct layer {
    const std::string name;
    dense w;
    bank b;
    std::unique_ptr<table> memory;
    state cache;
    int index;

    static path bank_file(const path & root, int i) {
        const auto dir = root / (i == 0 ? "layer0" : "banks");
        const auto base = "River-1-Base-blk" + std::to_string(i);
        const auto mixed = dir / (base + "-IQ1_S-IQ2_XXS.gguf");
        return std::filesystem::exists(mixed) ? mixed : dir / (base + "-IQ1_S.gguf");
    }

    layer(const config & c, const path & root, int i, std::vector<std::string> & paths) :
        name("layers." + std::to_string(i) + "."),
        w(root / "banks" / ("River-1-Base-blk" + std::to_string(i) + "-dense-BF16.gguf")),
        b(bank_file(root, i), i, c.latent_dim, c.intermediate, paths), index(i) {
        if (c.tables.count(i)) {
            memory = std::make_unique<table>(root / "banks", i, c.tables.at(i), paths);
        }
    }

    void inject(graph & g, const config & c, vec & x, transfer & tx) {
        tx.finish();
        vec rows(24 * table::width);
        ggml_get_type_traits(GGML_TYPE_IQ4_NL)->to_float(tx.ptr(), rows.data(), rows.size());
        for (float & a : rows) { a = bf(a); }
        const int n = c.width;
        auto kv = g.linear(w, name + "engram.wkv", rows, 5*n);
        const auto & q = w.values(name + "engram.q", n, 4);
        const auto & k = w.values(name + "engram.k", n, 4);
        for (int i = 0; i < 4*n; i += n) {
            float dot = 0;
            for (int j = i; j < i+n; ++j) { dot += x[j] * (q[j] * k[j]) * kv[j]; }
            dot *= inv_rms(x.data()+i, n, 1e-6f) * inv_rms(kv.data()+i, n, 1e-6f) / std::sqrt(float(n));
            float gate = sigmoid(dot / std::sqrt(std::hypot(dot, 1e-3f)));
            for (int j = 0; j < n; ++j) { x[i+j] = bf(x[i+j] + gate * kv[4*n+j]); }
        }
    }

    vec attention(graph & g, const config & c, const vec & x, int pos) {
        const auto p = name + "attn.";
        mix m(g, w, p + "mhc.", x);
        auto h = g.norm(w, p, m.read, c.rank);
        auto q = g.linear(w, p + "w_q", h, c.width);
        auto gate = g.linear(w, p + "attn_gate", h, c.heads);
        bool global = c.global(index);
        int width = (global ? c.global_kv : c.local_kv) * c.hd;
        if (global) {
            h = cache.kv.step(w, p + "sconv_c", g.linear(w, p + "w_c", h, c.mla));
        }
        auto k = g.linear(w, p + "w_k", h, width);
        auto v = g.linear(w, p + "w_v", h, width);
        if (!global) { k = cache.kv.step(w, p + "sconv_k", std::move(k)); }
        auto y = cache.attend(g, c, pos, global, q, k, v, gate);
        auto branch = g.linear(w, p + "w_o", y, c.width);
        return m.apply(x, cache.attn.step(w, name + "sconv_attn", std::move(branch)));
    }

    routing select(graph & g, const vec & h) {
        const auto p = name + "mlp.";
        const auto key = p + "router";
        vec bias = w.values(p + "router_bias", experts);
        check(w.matrix(key, int(h.size()), experts)->type == (index ? GGML_TYPE_BF16 : GGML_TYPE_F32),
              "unexpected router precision");
        auto logits = g.linear(w, key, h, experts, index != 0);
        if (index != 0) {
            for (float & v : bias) { v = bf(v); }
        }
        auto r = route(logits.data(), bias.data());
        for (float & scale : r.weights) { scale = bf(scale); }
        return r;
    }

    vec mlp(graph & g, const config & c, const vec & x, maya::ds4::EgReader & reader, step_result & result) {
        const auto p = name + "mlp.";
        mix m(g, w, p + "mhc.", x);
        auto h = g.norm(w, p, m.read, c.rank);
        auto r = select(g, h);
        result.routes.push_back(r);
        transfer tx(reader, b.bytes, g.staging);
        b.submit(tx, r);
        result.expert_bytes += tx.size();
        auto down = g.linear(w, p + "w_latent_down", h, c.latent_dim);
        auto latent_x = g.norm(w, p + "latent_", down);
        auto s0 = g.shared(w, name + "shared.0.", h, c.shared);
        auto s1 = g.shared(w, name + "shared.1.", h, c.shared);
        auto combined = g.routed(c, b, tx, r, latent_x);
        auto y = g.linear(w, p + "w_latent_up", combined, c.width);
        for (int j = 0; j < c.width; ++j) { y[j] = bf(bf(y[j] + s0[j]) + s1[j]); }
        return m.apply(x, cache.mlp.step(w, name + "sconv_mlp", std::move(y)));
    }
};

} // namespace

struct model::impl {
    config c;
    graph g;
    dense embedding;
    std::vector<std::unique_ptr<layer>> blocks;
    std::unique_ptr<dense> readout;
    maya::ds4::EgReader reader;
    std::array<uint32_t, 4> grams;
    int pos = 0;

    impl(const path & root, int threads, int prefix) :
        c(root / "meta"), g(threads), embedding(root / "banks" / "River-1-Base-embedding-BF16.gguf") {
        check(prefix >= 0 && prefix <= c.layers, "invalid layer count");
        grams.fill(c.pad);
        std::vector<std::string> paths;
        for (int i = 0; i < (prefix ? prefix : c.layers); ++i) {
            blocks.push_back(std::make_unique<layer>(c, root, i, paths));
            if (blocks.back()->b.bytes > g.staging.size()) {
                g.staging.resize(blocks.back()->b.bytes);
            }
        }
        if (!prefix) {
            readout = std::make_unique<dense>(root / "banks" / "River-1-Base-readout-BF16.gguf");
        }
        reader.start(paths, 4);
    }

    step_result step(int token, bool capture_states) {
        check(token >= 0 && token < c.vocab, "token id outside vocabulary");
        check(pos < c.max_ctx, "context exhausted");
        std::copy_backward(grams.begin(), grams.end()-1, grams.end());
        grams[0] = c.token_map[token];
        step_result result;
        std::map<int, std::unique_ptr<transfer>> lookup;
        for (auto & l : blocks) {
            if (l->memory) {
                auto & tx = lookup[l->index];
                tx = std::make_unique<transfer>(reader, 24 * table::row_bytes);
                l->memory->submit(*tx, grams);
                result.table_bytes += tx->size();
            }
        }
        auto h = g.norm(embedding, "embed.", embedding.embed(token, c.vocab, c.width), c.rank);
        vec x;
        x.reserve(4 * c.width);
        for (int i = 0; i < 4; ++i) { x.insert(x.end(), h.begin(), h.end()); }
        for (auto & l : blocks) {
            if (l->memory) { l->inject(g, c, x, *lookup.at(l->index)); }
            x = l->attention(g, c, x, pos);
            x = l->mlp(g, c, x, reader, result);
            if (capture_states) { result.states.insert(result.states.end(), x.begin(), x.end()); }
        }
        if (readout) {
            mix final(g, *readout, "final.mhc.", x, true);
            h = g.norm(*readout, "final.", final.read, c.rank);
            result.output = g.linear(*readout, "output_proj", h, c.vocab, false);
        } else {
            result.output = std::move(x);
        }
        check(std::all_of(result.output.begin(), result.output.end(), [](float v) { return std::isfinite(v); }),
              "nonfinite model output");
        ++pos;
        return result;
    }
};

model::model(const std::string & root, int threads, int prefix) : p(std::make_unique<impl>(root, threads, prefix)) {}
model::~model() = default;
int model::eos() const { return p->c.eos; }

step_result model::decode(int token, bool capture_states) {
    try {
        return p->step(token, capture_states);
    } catch (...) {
        reset();
        throw;
    }
}

void model::reset() {
    p->pos = 0;
    p->grams.fill(p->c.pad);
    for (auto & l : p->blocks) { l->cache = state{}; }
}

} // namespace river1
