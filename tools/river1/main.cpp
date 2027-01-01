#include "model.h"
#include <nlohmann/json.hpp>

#include <fstream>
#include <iostream>

using json = nlohmann::json;

int main(int argc, char ** argv) try {
    if (argc < 3) {
        std::cerr << "usage: llama-river1 ROOT '[token,...]' [--threads N] [--predict N] [--prefix N]"
                     " [--dump FILE] [--states FILE] [--trace] [--repeat N]\n";
        return 2;
    }
    const auto ids = std::string(argv[2]) == "-" ? json::parse(std::cin) : json::parse(argv[2]);
    if (!ids.is_array() || !std::all_of(ids.begin(), ids.end(), [](const json & v) {
            return v.is_number_integer() && v >= 0 && v < 128256;
        })) {
        throw std::invalid_argument("expected an array of River-1 token ids");
    }
    const auto prompt = ids.get<std::vector<int>>();
    int threads = 4, prefix = 0, predict = 0, repeat = 1;
    bool trace = false;
    std::string dump, states;
    for (int i = 3; i < argc; ++i) {
        std::string key = argv[i];
        if (key == "--trace") { trace = true; continue; }
        if (++i == argc) { throw std::invalid_argument("missing value for " + key); }
        if (key == "--dump") { dump = argv[i]; }
        else if (key == "--states") { states = argv[i]; }
        else if (key == "--threads") { threads = std::stoi(argv[i]); }
        else if (key == "--prefix") { prefix = std::stoi(argv[i]); }
        else if (key == "--predict") { predict = std::stoi(argv[i]); }
        else if (key == "--repeat") { repeat = std::stoi(argv[i]); }
        else { throw std::invalid_argument("unknown option " + key); }
    }
    if (prompt.empty() || predict < 0 || repeat < 1 || (prefix && predict)) {
        throw std::invalid_argument("need a prompt, generation requires the full model");
    }
    river1::model session(argv[1], threads, prefix);
    std::ofstream out, residual;
    if (!states.empty()) {
        residual.exceptions(std::ios_base::badbit | std::ios_base::failbit);
        residual.open(states, std::ios::binary);
    }
    if (!dump.empty()) {
        out.exceptions(std::ios_base::badbit | std::ios_base::failbit);
        out.open(dump, std::ios::binary);
    }
    for (int run = 0; run < repeat; ++run) {
        session.reset();
        auto tokens = prompt;
        int remaining = predict;
        for (size_t i = 0; i < tokens.size(); ++i) {
            auto step = session.decode(tokens[i], !states.empty());
            if (!states.empty()) {
                residual.write(reinterpret_cast<const char *>(step.states.data()), step.states.size()*sizeof(float));
            }
            json row{{"position", i}, {"token", tokens[i]}, {"layers", step.routes.size()},
                     {"expert_bytes", step.expert_bytes}, {"table_bytes", step.table_bytes}};
            if (trace) {
                for (const auto & r : step.routes) { row["routes"].push_back(r.ids); }
            }
            if (!dump.empty()) {
                out.write(reinterpret_cast<const char *>(step.output.data()), step.output.size()*sizeof(float));
            }
            if (!prefix) {
                int next = int(std::max_element(step.output.begin(), step.output.end()) - step.output.begin());
                row["argmax"] = next;
                if (i+1 == tokens.size() && remaining > 0) {
                    row["generated"] = next;
                    if (--remaining && next != session.eos()) { tokens.push_back(next); }
                }
            }
            std::cout << row.dump() << std::endl;
        }
    }
    if (residual.is_open()) { residual.close(); }
    if (out.is_open()) { out.close(); }
    return 0;
} catch (const std::exception & e) {
    std::cerr << "River-1: " << e.what() << '\n';
    return 1;
}
