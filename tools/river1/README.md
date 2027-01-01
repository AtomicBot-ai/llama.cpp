# River-1 component replay

This opt-in Linux tool exercises the routed branch of one River-1 layer on a captured
token. The normal llama loader and server do not yet support River-1.
Attention, residual streams, the shared experts, readout and KV state are
outside this test. The changes do not introduce a new public model type.

Use [Project Maya](https://github.com/mw00/project-maya) at commit
`58ad9406b09306780e809c23f8ec70463f398b73` (the Atomic Engine pin).
Maya's buffered EgReader runs four read threads. It reads only the selected
16 gate, up and down slices from GGUF into compact slots, plus optionally
the 48 Engram rows. GGML runs the latent SwiGLU on CPU. OS page caching
applies. This does not measure uncached SSD speed or GPU throughput.

```sh
cmake -S . -B build -DLLAMA_BUILD_SERVER=OFF -DGGML_CUDA=OFF \
  -DLLAMA_RIVER1_MAYA_DIR=/absolute/path/to/project-maya
cmake --build build --target test-river1 llama-river1-replay -j 8
build/bin/test-river1
build/bin/llama-river1-replay layer.gguf input.bin engram.json tokens.json out.f32 \
  layer1.bf16 layer30.bf16 rows.bf16
```

The [source checkpoint](https://huggingface.co/riverai-org/River-1-Base/tree/89ec1a28776df17cd27a4289a83b4ff00e93e298)
uses a biased ranking but unbiased sigmoid weights. The replay input is
little-endian FP32 with 1536 raw router logits, 1536 selection biases
and a normalized 4096-element latent vector, in that order. The JSON
input contains a `tokens` array of consecutive token ids ending at the
current token within one document. Earlier documents must be omitted.
Use the checkpoint's engram.json. An optional `layer` field sets the MoE layer index (0 to 61, default 0).
By default the optional tables are raw BF16 with
160 columns and no header. The output files contain the 4096 FP32 values
before latent up-projection and, optionally, the two 24-row gathers.

To test the smaller tables, add `"iq4_layer": 1` or `"iq4_layer": 30` to
the same JSON file. Pass the corresponding pair of IQ4_NL GGUF shards
in ascending order instead of the two BF16 files. Each shard has a
`river1.first_row` uint64 and one `blk.<layer>.engram.table.<part>`
tensor. The tool fetches 24 rows (2160 bytes) for this layer through
Maya and writes the decoded values in FP32, in lookup order.

The experimental component file stores `river1.expert_ids` as a sorted
int32 array of original indices and `blk.<layer>.ffn_{gate,up,down}_exps.weight`
as IQ1_S, IQ1_M or IQ2_XXS. The HF matrices must be transposed per expert.
The tool rejects incomplete routes, malformed maps and failed reads.
