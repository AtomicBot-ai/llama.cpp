#pragma once

#include "river1.h"

#include <memory>
#include <string>
#include <vector>

namespace river1 {

struct step_result {
    std::vector<float> output; // FP32 logits, or four residual streams in explicit prefix mode
    std::vector<routing> routes;
    std::vector<float> states; // optional post-block residuals in layer order
    uint64_t expert_bytes = 0;
    uint64_t table_bytes = 0;
};

// One independent document per session. The caller supplies ids from the source tokenizer.
class model {
public:
    model(const std::string & root, int threads, int prefix_layers = 0);
    ~model();
    step_result decode(int token, bool capture_states = false);
    void reset();
    int eos() const;

private:
    struct impl;
    std::unique_ptr<impl> p;
};

} // namespace river1
