"""Stream the pinned AtomicChat River-1 release into 15 or four GGUFs. Uses only Python's standard library."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen
import zlib

BASE = "https://huggingface.co/AtomicChat/River-1-Base-GGUF/resolve/"
RECIPE = "83f35a8e78198ec23c600389f9a37b6bd86d3a0c57e948e6a576ae3edbf5adb9"
SMALL_RECIPE = "cc7630ab96651dff63e2cb50190334fab8401e64e1a074a3903ed737d8fe3888"
BUF = 8 << 20


def shard_name(n):
    return f"River-1-Base-Maya-Mixed-IQ1_S-{n:05d}-of-00130.gguf"


def use_numbered_source(src, recipe):
    """Only accept a complete, verified mapping from the Hub's numbered release."""
    if not any((src/shard_name(i)).exists() for i in range(1,131)):
        return
    expected = {shard_name(i) for i in range(1,131)}
    by_hash = {}
    for line in (src/"SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        if name in expected:
            if digest in by_hash or not (src/name).is_file():
                raise ValueError(f"duplicate hash or missing shard: {name}")
            by_hash[digest] = name
            expected.remove(name)
    sources = [entry for part in recipe["parts"] for entry in part["sources"]]
    if expected or len(sources) != 130 or set(by_hash) != {s["sha256"] for s in sources}:
        raise ValueError("numbered source does not match the pinned recipe")
    for entry in sources:
        entry["path"] = by_hash[entry["sha256"]]


def checked(data, expected, name):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA256 mismatch for {name}")
    return data


def small(url):
    with urlopen(url, timeout=90) as r:
        return r.read(16 << 20)


def chunks(src, base, info):
    name, size = info["path"], info["size"]
    if src:
        with (src/name).open("rb") as f:
            if f.seek(0, 2) != size:
                raise ValueError(f"wrong size for {name}")
            f.seek(0)
            yield from iter(lambda: f.read(BUF), b"")
        return
    pos = 0
    while pos < size:
        end = min(size, pos + (512 << 20)) - 1
        for retry in range(6):
            try:
                req = Request(base + name + f"?download=true&start={pos}", headers={"Range":f"bytes={pos}-{end}"})
                with urlopen(req, timeout=120) as r:
                    if r.status != 206 or r.getheader("Content-Range") != f"bytes {pos}-{end}/{size}":
                        raise IOError("server returned a different byte range")
                    while pos <= end:
                        data = r.read(min(BUF, end-pos+1))
                        if not data:
                            raise IOError(f"unexpected EOF in {name}")
                        pos += len(data)
                        yield data
                break
            except OSError:
                if retry == 5:
                    raise
                time.sleep(2**retry)


def atomic_write(name, data):
    tmp = name.with_name(name.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(name)


def pack(src, out, base, part):
    dst = out/part["name"]
    tmp = dst.with_suffix(".partial")
    progress = dst.with_suffix(".progress")
    checksum = dst.with_suffix(".sha256")
    header = zlib.decompress(base64.b64decode(part["header"]))
    if dst.exists():
        if dst.stat().st_size != part["size"] or not checksum.is_file():
            raise ValueError(f"refusing to replace {dst}")
        with dst.open("rb") as f:
            h = hashlib.sha256()
            for chunk in iter(lambda: f.read(BUF), b""):
                h.update(chunk)
        if checksum.read_text() != f"{h.hexdigest()}  {dst.name}\n":
            raise ValueError(f"existing output failed checksum: {dst}")
        return
    done = json.loads(progress.read_text()) if progress.is_file() else []
    if len(done) > len(part["sources"]):
        raise ValueError("invalid progress file")
    total = hashlib.sha256(header)
    with tmp.open("r+b" if tmp.exists() else "w+b") as f:
        if done:
            if f.read(len(header)) != header:
                raise ValueError(f"wrong partial header in {tmp}")
        else:
            f.write(header)
        for i, info in enumerate(part["sources"]):
            payload = hashlib.sha256()
            if i < len(done):
                left = info["size"] - info["skip"]
                while left:
                    data = f.read(min(BUF, left))
                    if not data:
                        raise ValueError(f"truncated partial file {tmp}")
                    payload.update(data)
                    total.update(data)
                    left -= len(data)
                if payload.hexdigest() != done[i]:
                    raise ValueError(f"corrupt partial file {tmp}")
                continue
            original = hashlib.sha256()
            skipped = info["skip"]
            start = f.tell()
            for data in chunks(src, base, info):
                original.update(data)
                if skipped:
                    cut = min(skipped, len(data))
                    data = data[cut:]
                    skipped -= cut
                f.write(data)
                payload.update(data)
                total.update(data)
            if original.hexdigest() != info["sha256"] or f.tell()-start != info["size"]-info["skip"]:
                raise ValueError(f"source mismatch: {info['path']}")
            f.flush()
            done.append(payload.hexdigest())
            atomic_write(progress, json.dumps(done).encode())
            print(dst.name, i+1, "/", len(part["sources"]), info["path"], flush=True)
        if f.tell() != part["size"]:
            raise ValueError("wrong output size")
        f.truncate()
    atomic_write(checksum, f"{total.hexdigest()}  {dst.name}\n".encode())
    tmp.replace(dst)
    progress.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--source", type=Path, help="original or numbered 130 GGUFs with SHA256SUMS, meta, LICENSE and NOTICE")
    parser.add_argument("--max-50gb", action="store_true", help="11 weight parts and four Engram tables, all under 50 GB")
    parser.add_argument("--recipe", type=Path, help="local copy of the selected packing recipe")
    parser.add_argument("--jobs", type=int, default=4, choices=range(1,5))
    args = parser.parse_args()
    name = "packed-50gb-v1.json" if args.max_50gb else "packed-v1.json"
    raw = args.recipe.read_bytes() if args.recipe else small(BASE + "main/" + name)
    recipe = json.loads(checked(raw, SMALL_RECIPE if args.max_50gb else RECIPE, "packing recipe"))
    base = BASE + recipe["revision"] + "/"
    out = args.out
    if args.source and args.source.resolve() == out.resolve():
        parser.error("use a separate output directory")
    if args.source:
        use_numbered_source(args.source, recipe)
    out.mkdir(parents=True, exist_ok=True)
    (out/"meta").mkdir(exist_ok=True)
    if args.max_50gb:
        (out/"banks").mkdir(exist_ok=True)
    for name, digest in recipe["metadata"].items():
        data = (args.source/name).read_bytes() if args.source else small(base + name)
        checked(data,digest,name)
        if (out/name).exists():
            checked((out/name).read_bytes(),digest,name)
        else:
            atomic_write(out/name,data)
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(lambda p: pack(args.source,out,base,p),recipe["parts"]))
    sums = ""
    for p in recipe["parts"]:
        digest = (out/p["name"]).with_suffix(".sha256").read_text().split()[0]
        sums += f"{digest}  {p['name']}\n"
    sums += "".join(f"{h}  {n}\n" for n,h in recipe["metadata"].items())
    atomic_write(out/"SHA256SUMS",sums.encode())
    print("GGUF files complete:", len(recipe["parts"]), flush=True)


if __name__ == "__main__":
    main()
