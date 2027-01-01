# River-1 with Maya

The opt-in `llama-river1-model` C++ library and `llama-river1` executable
implement single-document, incremental River-1-Base inference on Linux.
They consume the AtomicChat component layout. The normal llama model
loader, llama-cli, llama-server and Atomic Chat do not load this layout.
The runtime uses ggml CPU kernels. Maya serves the routed weights and Engram
rows from local files. There is no CUDA compute path in this target.

Use [Project Maya](https://github.com/mw00/project-maya) at commit
`58ad9406b09306780e809c23f8ec70463f398b73` (the Atomic Engine pin).
Maya's buffered EgReader runs four read threads. It reads only the selected
16 gate, up and down slices per layer into compact slots. It prefetches the
48 Engram rows when the token arrives. Expert transfers overlap the latent
and shared projections. OS page caching
applies. This does not measure uncached SSD speed or GPU throughput.

```sh
cmake -S . -B build -DLLAMA_BUILD_SERVER=OFF -DGGML_CUDA=OFF \
  -DLLAMA_RIVER1_MAYA_DIR=/absolute/path/to/project-maya
cmake --build build --target test-river1 llama-river1 llama-river1-replay -j 8
build/bin/test-river1
```

## Input tree

The [AtomicChat release](https://huggingface.co/AtomicChat/River-1-Base-GGUF)
originally shipped as 130 components. Choose a layout below and use a separate
directory for each. The executable itself never downloads files or runs HF code.

### Numbered Hub download

```sh
hf download AtomicChat/River-1-Base-GGUF --local-dir ROOT
(cd ROOT && sha256sum --check SHA256SUMS)
```

The 130 numbered files form one mixed-precision River model. Part 1 stores
the embedding. Parts 2–125 alternate between dense and expert weights for
blocks 0–61. Parts 126–129 store four Engram halves, followed by the readout
in part 130. The runner opens the component GGUFs individually through Maya.
They are not inputs to a generic GGUF merge command. Previous builds can
still use the [original files](https://huggingface.co/AtomicChat/River-1-Base-GGUF/tree/389e9223c2ad8c3585e9de647a9e0a282e9240f6).
Both packing modes accept either set of names with `--source`. Keep the
included SHA256SUMS for the numbered set.

### Files under 50 GB

The 15-file layout uses eleven numbered weight files in ROOT and four
unchanged IQ4_NL Engram files in ROOT/banks. All fifteen are required.
The largest file is 49,845,810,560 bytes. A shard can contain different
ranges of dense and expert layers to stay below the limit.

```sh
python3 tools/river1/pack.py ROOT --max-50gb
# Alternative using the original 130 files
python3 tools/river1/pack.py ROOT --max-50gb --source ORIGINAL
(cd ROOT && sha256sum --check SHA256SUMS)
```

Use `--recipe /path/to/packed-50gb-v1.json` with `--source` to work
offline. Both recipes read the same pinned revision of the model.
Keep outputs from different packing modes in separate directories.

### Four GGUFs

From this checkout, use Python 3.10+ and allow at least 674 GB for the
output. The first command streams the public components straight into the
four files. If you have already downloaded the full component tree, use
the second command instead. For offline use, also supply
`--recipe /path/to/packed-v1.json` from the model repository.

```sh
python3 tools/river1/pack.py ROOT
# Alternative using existing components in ORIGINAL
python3 tools/river1/pack.py ROOT --source ORIGINAL
(cd ROOT && sha256sum --check SHA256SUMS)
```

The packer verifies the pinned recipe and the original SHA-256 of every
component, including the original GGUF header. It copies tensor bytes without
decoding or requantizing them. It keeps the calibration metadata per layer.
Each part holds one Engram half and a contiguous range of layers. The first
part also holds the embedding, and the last part holds the readout.

| Part | Blocks (zero-based) | Engram layer, half | Bytes |
|---|---|---|---:|
| 1 | 0-15 | 1, first | 172,266,926,112 |
| 2 | 16-31 | 1, second | 169,330,898,112 |
| 3 | 32-46 | 30, first | 160,603,930,912 |
| 4 | 47-61 | 30, second | 171,467,696,160 |

Use `--jobs 1` for sequential transfers. Run the same command after an
interruption. It verifies already written components and restarts the
unfinished component of each shard. Output checksums are generated locally.
The model loader rejects incomplete four-part sets. The standalone replay
tools still expect the individual components.

### Original components

Keep the original file names and use the exact [source metadata](https://huggingface.co/riverai-org/River-1-Base/tree/89ec1a28776df17cd27a4289a83b4ff00e93e298)
included with the release.

```text
ROOT/meta/{config.json,engram.json,tokenizer.json}
ROOT/banks/River-1-Base-{embedding,readout}-BF16.gguf
ROOT/banks/River-1-Base-blk{0..61}-dense-BF16.gguf
ROOT/layer0/River-1-Base-blk0-IQ1_S-IQ2_XXS.gguf
ROOT/banks/River-1-Base-blk{1..61}-{IQ1_S,IQ1_S-IQ2_XXS}.gguf
ROOT/banks/River-1-Base-Engram-{1,30}-{0,1}-IQ4_NL.gguf
```

Each block uses one expert file. If both are present the mixed bank wins.
The complete graph requires all 1,536 expert IDs in order. Dense tensors
retain HF names and orientation. The loader transposes linear weights once,
keeps them resident, and reads only the required token embedding. The pilot
uses BF16 projections with FP32 controllers and a first-layer FP32 router.
It does not emulate the vendor's NVFP4/MXFP8 arithmetic.

## Decode

```sh
# Full base completion. Requires the Python tokenizers package.
python3 tools/river1/generate.py ROOT 'The capital of France is' \
  --binary build/bin/llama-river1 --tokens 4 --threads 8

# Direct token ids. Supply BOS explicitly, or pass - to read the JSON array on stdin.
build/bin/llama-river1 ROOT '[128000,791]' --predict 4 --dump logits.f32

# Check only the first two complete blocks while later weights are pending.
build/bin/llama-river1 ROOT '[128000,791]' --prefix 2 --trace --repeat 2 --dump prefix.f32
```

Each output line records one consumed token, position, block count and
logical Maya bytes. `--trace` includes the ranked expert IDs. `--predict N`
selects up to N greedy tokens, stopping at EOS. `--repeat N` resets all KV,
convolution and n-gram state at document boundaries. `--dump` emits FP32
logits [step, vocabulary] or, only with `--prefix N`, residual streams
[step, 4, width] at the end of N blocks. Prefix runs cannot generate.
`--states` captures [step, layer, 4, width] for comparisons.

The model runs gated embedding RMSNorm, four mHC streams, Sinkhorn residual
transport, local GQA with partial adjacent RoPE, global projected MLA with
clipped SSMax, exclusive attention, causal four-tap convolutions, routed
latent SwiGLU, two shared experts, stream collapse and the output projection.
Local KV history is bounded. Global KV grows with the prompt. The 16 global
blocks alone store 512 KiB per cached position in FP32 before allocation
rounding. The source context limit is not a tested memory or speed guarantee.
The released mix requests 5,010,096,128 expert bytes plus 4,320 table bytes per
token. The largest expert staging buffer is 83 MiB.

## Validation

On a test worker with the reviewed Python reference in the `meta` package,
PyTorch, NumPy, tokenizers and the matching transformers version, run from
the directory containing `meta`. Set `FORK` to the absolute checkout path.

```sh
export PYTHONPATH="$PWD:$FORK/gguf-py"
python3 "$FORK/tools/river1/test-reference.py" "$FORK/build/bin/llama-river1" --layers 5
python3 "$FORK/tools/river1/test-reference.py" "$FORK/build/bin/llama-river1" --layers 62
```

These tests generate temporary narrow BF16 expert banks and real IQ4_NL
row encodings. They exercise both attention types, local eviction, global
growth, both lookups, prefill vs decode, reset, invalid tokens and greedy
continuation. They compare individual blocks on identical inputs and
report accumulated logit drift against HF. `--strict-logits` additionally
requires relative L2 below 5%. The 62-block fixture currently exceeds that
target on the Lambda CPU. Different BF16 rounding can change subsequent
top-16 selections. Always report the measured drift separately from the
block checks. Full checkpoint quality and hardware fit remain unverified.

## Isolated component replay

```sh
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
