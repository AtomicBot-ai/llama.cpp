#pragma once

#include "river1.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"

namespace river1 {

struct projections {
    ggml_tensor * gate;
    ggml_tensor * up;
    ggml_tensor * down;
    size_t bytes;
};

inline ggml_tensor * round_bf16(ggml_context * ctx, ggml_tensor * x) {
    return ggml_cast(ctx, ggml_cast(ctx, x, GGML_TYPE_BF16), GGML_TYPE_F32);
}

// Maya packs the chosen experts in rank order, so ids index slots, never source ids.
inline ggml_tensor * build_experts(ggml_context * ctx, const projections & w, const routing & r, const float * x) {
    auto * slots = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, top_k, 1);
    auto * ids = static_cast<int32_t *>(slots->data);
    std::iota(ids, ids + top_k, 0);
    const auto width = w.gate->ne[0];
    auto * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, width, 1, 1);
    std::copy_n(x, width, static_cast<float *>(input->data));
    auto rounded = [&](ggml_tensor * t) {
        return w.gate->type == GGML_TYPE_BF16 ? round_bf16(ctx, t) : t;
    };
    auto * gate = rounded(ggml_mul_mat_id(ctx, w.gate, input, slots));
    auto * up   = rounded(ggml_mul_mat_id(ctx, w.up, input, slots));
    auto * act  = rounded(ggml_mul(ctx, rounded(ggml_silu(ctx, gate)), up));
    auto * down = rounded(ggml_mul_mat_id(ctx, w.down, act, slots));
    auto * weights = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, top_k);
    std::copy_n(r.weights.data(), top_k, static_cast<float *>(weights->data));
    auto * weighted = ggml_mul(ctx, down, weights);
    return ggml_sum_rows(ctx, ggml_cont(ctx, ggml_transpose(ctx, weighted)));
}

} // namespace river1
