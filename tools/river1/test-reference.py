"""Compare single-token C++ decode with a full-sequence River HF forward.

Run on the model test worker with the pinned, reviewed source package on
PYTHONPATH as 'meta', alongside gguf-py. No downloads or CUDA required.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import gguf
import numpy as np
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from meta.modeling_river1 import (
    EngramHash, NumericalContract, River1Config, River1FinalBlock,
    River1GatedRMSNorm, River1Layer, _River1LayerCache,
)

Q = gguf.GGMLQuantizationType
NAME = "River-1-Base-"
TOKENS = [1, 21, 12, 4, 33, 5, 21, 12, 4, 33, 5]


def write(file, tensors, *, start=None, bank=False):
    writer = gguf.GGUFWriter(file, "river1-component")
    if bank:
        writer.add_array("river1.expert_ids", list(range(1536)))
    if start is not None:
        writer.add_uint64("river1.first_row", start)
    for name, t in tensors.items():
        if isinstance(t, np.ndarray):
            writer.add_tensor(name, t, raw_dtype=Q.IQ4_NL)
        elif t.dtype == torch.float32:
            writer.add_tensor(name, t.contiguous().numpy(), raw_dtype=Q.F32)
        else:
            assert t.dtype == torch.bfloat16
            writer.add_tensor(name, t.contiguous().view(torch.uint8).numpy(), raw_dtype=Q.BF16)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def initialize(module):
    for name, w in module.named_parameters():
        if name.endswith("norm.weight") or name in ("engram.q", "engram.k"):
            w.uniform_(0.85, 1.15)
        elif ".weight." in name:
            w.normal_(0.9 if name.endswith(".0") else 0.1, 0.04)
        elif name.endswith("residual_bias"):
            w.copy_(torch.eye(4) * 4)
        elif name.endswith("mhc.scale"):
            w.fill_(0.4)
        elif w.ndim == 1:
            w.normal_(0, 0.12)
        else:
            fan_in = w.shape[-1] if name.endswith("mhc.projection") else w.shape[-2]
            w.copy_(torch.randn(w.shape) * (0.65 / fan_in ** 0.5))


def make_config(root, source, layers):
    cfg = json.loads((source / "config.json").read_text())
    indices = [1, 30] if layers == 62 else [1, 3]
    cfg.update(hidden_size=64, vocab_size=64, num_hidden_layers=layers, gated_norm_rank=8,
               latent_dim=16, expert_intermediate_size=32, shared_expert_intermediate_size=32,
               num_attention_heads=4, head_dim=16, global_mla_head_dim=16, rotary_dim=8,
               local_kv_heads=2, global_kv_heads=1, global_mla_kv_heads=4, global_mla_latent_dim=16,
               sliding_window=4, bos_token_id=1, pad_token_id=0, eos_token_id=2, max_position_embeddings=32)
    cfg["engram_config"].update(layers=indices, table_rows={str(i): 240 for i in indices})
    asset = dict(hash_algorithm="splitmix64-multiplicative-xor-v1", heads=8, max_ngram=4,
                 token_map=[i % 41 for i in range(64)], pad_compressed_id=43,
                 layers=[dict(layer=i, offsets=list(range(0, 240, 10)), primes=[7]*24,
                              multipliers=[3+i, 7, 11, 13]) for i in indices])
    meta = root / "meta"
    meta.mkdir()
    (meta / "config.json").write_text(json.dumps(cfg))
    (meta / "engram.json").write_text(json.dumps(asset))
    return River1Config.from_json_file(str(meta / "config.json")), EngramHash(asset)


@torch.inference_mode()
def fixture(root, source, layers):
    torch.manual_seed(719)
    torch.set_num_threads(1)
    rng = np.random.default_rng(23)
    cfg, hasher = make_config(root, source, layers)
    banks = root / "banks"
    banks.mkdir()
    (root / "layer0").mkdir()
    tokens = torch.tensor(TOKENS)
    positions = torch.arange(len(tokens))
    rows = hasher.addresses(hasher.grams(tokens))
    embed = River1GatedRMSNorm(cfg.hidden_size, cfg.layer_norm_eps, cfg.gated_norm_rank)
    initialize(embed)
    embedding = torch.randn(cfg.vocab_size, cfg.hidden_size).bfloat16()
    write(banks / (NAME + "embedding-BF16.gguf"), dict(token_embed=embedding, **embed.state_dict(prefix="embed.")))
    x = embed(embedding[tokens])[:, None, :].repeat(1, 4, 1)
    routes, blocks = [], []
    initial = x.clone()
    cached = x.clone()
    precise = x.clone()
    def exact(h, w, _):
        return (h.double() @ w.double()).float().to(h.dtype)

    for i in range(layers):
        block = River1Layer(cfg, i)
        initialize(block)
        lookups = None
        if block.engram is not None:
            codes = rng.integers(0, 256, (240, 5, 18), dtype=np.uint8)
            codes[:, :, :2] = np.array([0.002], dtype=np.float16).view(np.uint8)
            codes = codes.reshape(240, 90)
            block.engram.table.copy_(torch.from_numpy(gguf.dequantize(codes, Q.IQ4_NL)))
            for part, start in enumerate([0, 120]):
                write(banks / f"{NAME}Engram-{i}-{part}-IQ4_NL.gguf",
                      {f"blk.{i}.engram.table.{part}": codes[start:start+120]}, start=start)
            lookups = rows[:, hasher.layer_to_pos[i]]
        dense = {k: t for k, t in block.state_dict(prefix=f"layers.{i}.").items()
                 if ".expert_mlp." not in k and not k.endswith("engram.table")}
        write(banks / f"{NAME}blk{i}-dense-BF16.gguf", dense)
        expert = block.mlp.expert_mlp
        # Narrow BF16 banks isolate the graph from IQ activation quantization.
        operands = {f"blk.{i}.ffn_{role}_exps.weight": getattr(expert, "w_" + role).transpose(1, 2)
                    for role in ("gate", "up", "down")}
        write((banks if i else root / "layer0") / f"{NAME}blk{i}-IQ1_S.gguf", operands, bank=True)
        kwargs = dict(linear_fn=lambda h, w, _: h @ w, expert_operand_fn=None,
                      contract=NumericalContract(), use_mx=False)
        hook = expert.register_forward_pre_hook(lambda module, args: routes.append(args[1].clone()))
        x = block(x, positions, torch.zeros_like(positions), engram_rows=lookups, **kwargs)
        hook.remove()
        precise = block(precise, positions, torch.zeros_like(positions), engram_rows=lookups,
                        **{**kwargs, "linear_fn": exact})
        cache = _River1LayerCache()
        for j in range(len(TOKENS)):
            sl = slice(j, j+1)
            cached[sl] = block(cached[sl], positions[sl], torch.zeros_like(positions[sl]), layer_cache=cache,
                               engram_rows=None if lookups is None else lookups[sl], **kwargs)
        blocks.append((block, lookups))
    final = River1FinalBlock(cfg)
    initialize(final)
    output = torch.randn(cfg.hidden_size, cfg.vocab_size).bfloat16()
    write(banks / (NAME + "readout-BF16.gguf"), dict(output_proj=output, **final.state_dict(prefix="final.")))
    logits = (final(x, cfg).float() @ output.float()).numpy()
    incremental = (final(cached, cfg).float() @ output.float()).numpy()
    full_precision = (final(precise, cfg).float() @ output.float()).numpy()

    @torch.inference_mode()
    def check_blocks(states):
        # Re-feed the actual C++ input streams to HF to isolate each block
        # from divergent top-16 choices in earlier layers.
        h = initial
        errors = []
        for i, (block, lookups) in enumerate(blocks):
            local = block(h, positions, torch.zeros_like(positions), engram_rows=lookups, **kwargs)
            h = torch.from_numpy(states[:, i]).bfloat16()
            errors.append(float((h-local).float().norm() / local.float().norm()))
        return max(errors)

    return logits, incremental, full_precision, torch.stack(routes, 1).numpy(), check_blocks


def verify(root, args):
    ref, incremental, full_precision, routes, check_blocks = fixture(root, args.meta, args.layers)
    dump = root / "output.f32"
    command = [args.binary, str(root), json.dumps(TOKENS), "--threads", "2", "--trace"]
    run = subprocess.run(command + ["--repeat", "2", "--dump", str(dump), "--states", str(root / "states.f32")],
                         capture_output=True, text=True)
    if run.returncode:
        raise RuntimeError(run.stderr)
    traces = [json.loads(line) for line in run.stdout.splitlines()]
    result, repeat = np.fromfile(dump, dtype=np.float32).reshape(2, *ref.shape)
    assert np.array_equal(result, repeat) and np.isfinite(result).all()
    assert len(traces) == len(TOKENS)*2 and traces[:len(TOKENS)] == traces[len(TOKENS):]
    assert all(t["table_bytes"] == 2*24*90 and t["expert_bytes"] == args.layers*3*16*16*32*2 for t in traces)
    selected = np.array([t["routes"] for t in traces[:len(TOKENS)]])
    recall = np.mean([np.isin(a, b).mean() for a, b in zip(selected.reshape(-1, 16), routes.reshape(-1, 16))])
    relative = np.linalg.norm(result-ref) / np.linalg.norm(ref)
    top = (result.argmax(1) == ref.argmax(1)).sum()
    print(f"layers={args.layers} tokens={len(TOKENS)} relative_l2={relative:.6f} "
          f"top1={top}/{len(TOKENS)} route_recall={recall:.6f} reset=exact", flush=True)
    actual = np.fromfile(root / "states.f32", dtype=np.float32).reshape(2, len(TOKENS), args.layers, 4, 64)
    assert np.array_equal(*actual)
    worst = check_blocks(actual[0])
    # Small changes in BF16 reduction order can cross router boundaries.
    # Measure that sensitivity independently with a second HF forward which
    # rounds dense dot products just once after double accumulation.
    sensitivity = np.linalg.norm(full_precision-ref) / np.linalg.norm(ref)
    cached = np.linalg.norm(incremental-ref) / np.linalg.norm(ref)
    print(f"worst_block_l2={worst:.6f} hf_cached_l2={cached:.6f} hf_dot_sensitivity={sensitivity:.6f}")
    assert worst < 0.005 and cached < 0.05
    print("5% logit parity:", "pass" if relative < 0.05 else "FAIL")
    assert relative <= max(0.05, sensitivity)
    assert recall > 0.94 and top >= len(TOKENS)-1
    generated = subprocess.check_output(command + ["--predict", "3"], text=True)
    decoded = [json.loads(line) for line in generated.splitlines() if "generated" in line]
    assert decoded[0]["generated"] == int(result[-1].argmax())
    assert len(decoded) == 3 or decoded[-1]["generated"] == 2
    for a, b in zip(decoded, decoded[1:]):
        assert b["token"] == a["generated"]
    # Exercise BOS handling and stdin ingestion with a small local tokenizer.
    tok = Tokenizer(models.WordLevel({f"w{i}": i for i in range(64)}))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(root / "meta" / "tokenizer.json"))
    prompt = " ".join(f"w{i}" for i in TOKENS[1:])
    wrapper = Path(__file__).with_name("generate.py")
    completion = subprocess.check_output([sys.executable, wrapper, root, prompt, "--binary", args.binary,
                                         "--tokens", "3", "--threads", "2"], text=True)
    assert completion.strip() == tok.decode([row["generated"] for row in decoded])
    bad_id = subprocess.run([args.binary, str(root), "[64]"], capture_output=True, text=True)
    assert bad_id.returncode > 0 and "outside vocabulary" in bad_id.stderr and not bad_id.stdout
    if args.strict_logits:
        assert relative < 0.05, "accumulated logits outside 5% relative L2"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary")
    parser.add_argument("--meta", type=Path, default=Path("meta"))
    parser.add_argument("--layers", type=int, choices=[5, 62], default=62)
    parser.add_argument("--strict-logits", action="store_true", help="require accumulated logit error below 5%")
    with tempfile.TemporaryDirectory() as tmp:
        verify(Path(tmp), parser.parse_args())
