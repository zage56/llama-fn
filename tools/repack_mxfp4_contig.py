#!/usr/bin/env python3
"""In-place shard-by-shard contiguous MXFP4 expert repacker for DeepSeek-V4.1 UD-Q4_K_XL.

Interleaves [gate_e, up_e, down_e] per expert inside each layer:
  - Matrix size: 5120 x 2304 in MXFP4 (368,640 blocks x 17 B = 6,266,880 B = 1,530 x 4096 B, rem4K = 0)
  - Expert stride: 3 x 6,266,880 B = 18,800,640 B (17.9297 MiB = 4,590 x 4096 B)
  - GGUF shard alignment: general.alignment = 4096 so every tensor & expert starts at an exact 4 KiB boundary.

Boundary layers split across adjacent GGUF shards (blk.6, blk.13, blk.26, blk.33) are consolidated into a
single shard using <= 4.82 GB temporary spill space, keeping peak extra SSD usage <= ~52 GiB (~48 GiB).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import struct
import sys
import zlib
from dataclasses import dataclass
from typing import Dict, List, Tuple

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGML_TYPE_MXFP4 = 39
MXFP4_BLOCK_BYTES = 17
MXFP4_QK = 32
PAGE_SIZE = 4096

# GGUF value types
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12


@dataclass
class GGUFTensorInfo:
    name: str
    dims: List[int]
    ttype: int
    offset: int  # relative to tensor_data_offset
    nbytes: int


@dataclass
class GGUFFileMeta:
    path: str
    version: int
    n_tensors: int
    n_kv: int
    kvs: List[Tuple[str, int, object]]
    tensors: List[GGUFTensorInfo]
    tensor_data_offset: int
    alignment: int


def _read_u32(f) -> int:
    return struct.unpack("<I", f.read(4))[0]


def _read_u64(f) -> int:
    return struct.unpack("<Q", f.read(8))[0]


def _read_str(f) -> str:
    n = _read_u64(f)
    return f.read(n).decode("utf-8")


def _read_kv_val(f, vtype: int):
    fmt_map = {
        GGUF_TYPE_UINT8: "<B",
        GGUF_TYPE_INT8: "<b",
        GGUF_TYPE_UINT16: "<H",
        GGUF_TYPE_INT16: "<h",
        GGUF_TYPE_UINT32: "<I",
        GGUF_TYPE_INT32: "<i",
        GGUF_TYPE_FLOAT32: "<f",
        GGUF_TYPE_UINT64: "<Q",
        GGUF_TYPE_INT64: "<q",
        GGUF_TYPE_FLOAT64: "<d",
    }
    if vtype in fmt_map:
        fmt = fmt_map[vtype]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    if vtype == GGUF_TYPE_BOOL:
        return struct.unpack("<?", f.read(1))[0]
    if vtype == GGUF_TYPE_STRING:
        return _read_str(f)
    if vtype == GGUF_TYPE_ARRAY:
        etype = _read_u32(f)
        cnt = _read_u64(f)
        return (etype, [_read_kv_val(f, etype) for _ in range(cnt)])
    raise ValueError(f"Unsupported GGUF KV type: {vtype}")


def _write_str(buf: bytearray, s: str) -> None:
    b = s.encode("utf-8")
    buf.extend(struct.pack("<Q", len(b)))
    buf.extend(b)


def _write_kv_val(buf: bytearray, vtype: int, val) -> None:
    fmt_map = {
        GGUF_TYPE_UINT8: "<B",
        GGUF_TYPE_INT8: "<b",
        GGUF_TYPE_UINT16: "<H",
        GGUF_TYPE_INT16: "<h",
        GGUF_TYPE_UINT32: "<I",
        GGUF_TYPE_INT32: "<i",
        GGUF_TYPE_FLOAT32: "<f",
        GGUF_TYPE_UINT64: "<Q",
        GGUF_TYPE_INT64: "<q",
        GGUF_TYPE_FLOAT64: "<d",
    }
    if vtype in fmt_map:
        buf.extend(struct.pack(fmt_map[vtype], val))
    elif vtype == GGUF_TYPE_BOOL:
        buf.extend(struct.pack("<?", bool(val)))
    elif vtype == GGUF_TYPE_STRING:
        _write_str(buf, val)
    elif vtype == GGUF_TYPE_ARRAY:
        etype, items = val
        buf.extend(struct.pack("<IQ", etype, len(items)))
        for item in items:
            _write_kv_val(buf, etype, item)
    else:
        raise ValueError(f"Unsupported GGUF KV type: {vtype}")


def _tensor_nbytes(dims: List[int], ttype: int) -> int:
    if ttype != GGML_TYPE_MXFP4:
        raise ValueError(f"Expected GGML_TYPE_MXFP4 ({GGML_TYPE_MXFP4}), got {ttype}")
    ne = 1
    for d in dims:
        ne *= d
    if ne % MXFP4_QK != 0:
        raise ValueError(f"Element count {ne} not divisible by {MXFP4_QK}")
    return (ne // MXFP4_QK) * MXFP4_BLOCK_BYTES


def read_gguf_meta(path: str) -> GGUFFileMeta:
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"{path}: invalid magic {magic!r}")
        version = _read_u32(f)
        if version != GGUF_VERSION:
            raise ValueError(f"{path}: expected GGUF v{GGUF_VERSION}, got v{version}")
        n_tensors = _read_u64(f)
        n_kv = _read_u64(f)
        kvs: List[Tuple[str, int, object]] = []
        alignment = 32
        for _ in range(n_kv):
            key = _read_str(f)
            vtype = _read_u32(f)
            val = _read_kv_val(f, vtype)
            if key == "general.alignment":
                alignment = int(val)
            kvs.append((key, vtype, val))

        tensors: List[GGUFTensorInfo] = []
        for _ in range(n_tensors):
            name = _read_str(f)
            nd = _read_u32(f)
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
            ttype = _read_u32(f)
            off = _read_u64(f)
            nbytes = _tensor_nbytes(dims, ttype) if ttype == GGML_TYPE_MXFP4 else 0
            tensors.append(GGUFTensorInfo(name=name, dims=dims, ttype=ttype, offset=off, nbytes=nbytes))

        pos = f.tell()
        rem = pos % alignment
        tensor_data_offset = pos if rem == 0 else pos + (alignment - rem)
        return GGUFFileMeta(
            path=path,
            version=version,
            n_tensors=n_tensors,
            n_kv=n_kv,
            kvs=kvs,
            tensors=tensors,
            tensor_data_offset=tensor_data_offset,
            alignment=alignment,
        )


def build_gguf_header(
    kvs: List[Tuple[str, int, object]],
    tensors: List[GGUFTensorInfo],
    alignment: int = PAGE_SIZE,
) -> Tuple[bytes, int]:
    buf = bytearray()
    buf.extend(GGUF_MAGIC)
    buf.extend(struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kvs)))
    for key, vtype, val in kvs:
        _write_str(buf, key)
        buf.extend(struct.pack("<I", vtype))
        _write_kv_val(buf, vtype, val)
    for t in tensors:
        _write_str(buf, t.name)
        buf.extend(struct.pack("<I", len(t.dims)))
        for d in t.dims:
            buf.extend(struct.pack("<Q", d))
        buf.extend(struct.pack("<IQ", t.ttype, t.offset))

    rem = len(buf) % alignment
    if rem != 0:
        buf.extend(b"\x00" * (alignment - rem))
    return bytes(buf), len(buf)


def discover_expert_shards(model_dir: str) -> Tuple[List[str], Dict[int, Dict[str, Tuple[str, GGUFTensorInfo, int]]]]:
    shards = sorted(glob.glob(os.path.join(model_dir, "*-?????-of-?????.gguf")))
    if not shards:
        raise FileNotFoundError(f"No sharded GGUF files found in {model_dir}")

    pat_split = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
    pat_gud = re.compile(r"^blk\.(\d+)\.ffn_gud_exps\.weight$")

    expert_shards: List[str] = []
    layers: Dict[int, Dict[str, Tuple[str, GGUFTensorInfo, int]]] = {}
    already_packed = []

    for spath in shards:
        meta = read_gguf_meta(spath)
        has_exp = False
        for t in meta.tensors:
            if pat_gud.match(t.name):
                already_packed.append((spath, t.name))
                continue
            m = pat_split.match(t.name)
            if m:
                has_exp = True
                il = int(m.group(1))
                kind = m.group(2)
                if t.ttype != GGML_TYPE_MXFP4:
                    raise ValueError(f"{spath}:{t.name} is type {t.ttype}, expected MXFP4 ({GGML_TYPE_MXFP4})")
                layers.setdefault(il, {})[kind] = (spath, t, meta.tensor_data_offset)
        if has_exp:
            expert_shards.append(spath)

    if already_packed and not layers:
        raise RuntimeError(f"Model already packed ({len(already_packed)} ffn_gud_exps tensors found)")
    if already_packed:
        raise RuntimeError("Partially packed model detected; aborting to avoid corruption")

    return expert_shards, layers


def validate_layout(layers: Dict[int, Dict[str, Tuple[str, GGUFTensorInfo, int]]]) -> Tuple[int, int]:
    if not layers:
        raise RuntimeError("No ffn_{gate,up,down}_exps tensors found")
    n_layers = max(layers.keys()) + 1
    if sorted(layers.keys()) != list(range(n_layers)):
        raise RuntimeError(f"Non-contiguous MoE layers: {sorted(layers.keys())}")

    exp_mat_bytes = None
    n_experts = None
    for il in range(n_layers):
        entry = layers[il]
        for kind in ("gate", "up", "down"):
            if kind not in entry:
                raise RuntimeError(f"Layer {il} missing ffn_{kind}_exps.weight")
            _, t, _ = entry[kind]
            if len(t.dims) != 3:
                raise RuntimeError(f"Layer {il} {kind} expected 3D tensor, got {t.dims}")
            if n_experts is None:
                n_experts = t.dims[2]
            elif t.dims[2] != n_experts:
                raise RuntimeError(f"Layer {il} {kind} n_expert={t.dims[2]} != {n_experts}")
            mat_b = t.nbytes // n_experts
            if mat_b % PAGE_SIZE != 0:
                raise RuntimeError(f"Layer {il} {kind} per-expert bytes {mat_b} not 4K-aligned (rem={mat_b % PAGE_SIZE})")
            if exp_mat_bytes is None:
                exp_mat_bytes = mat_b
            elif mat_b != exp_mat_bytes:
                raise RuntimeError(f"Layer {il} {kind} mat_bytes={mat_b} != {exp_mat_bytes}")

    assert exp_mat_bytes is not None and n_experts is not None
    return n_experts, exp_mat_bytes


def plan_shard_assignment(
    expert_shards: List[str],
    layers: Dict[int, Dict[str, Tuple[str, GGUFTensorInfo, int]]],
) -> List[Tuple[str, List[int]]]:
    """Assign each layer to a target shard cleanly (minimizing cross-shard spills)."""
    shard_idx = {p: i for i, p in enumerate(expert_shards)}
    buckets: List[List[int]] = [[] for _ in expert_shards]
    for il in sorted(layers.keys()):
        # Put layer in the shard that already holds its 'down' (or majority) matrix
        counts: Dict[int, int] = {}
        for kind in ("gate", "up", "down"):
            idx = shard_idx[layers[il][kind][0]]
            counts[idx] = counts.get(idx, 0) + 1
        target = max(counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]
        buckets[target].append(il)
    return [(expert_shards[i], buckets[i]) for i in range(len(expert_shards))]


def copy_slice(src_f, src_off: int, dst_f, size: int, chunk_size: int = 16 * 1024 * 1024, do_crc: bool = False) -> int:
    src_f.seek(src_off)
    rem = size
    crc = 0
    while rem > 0:
        n = min(rem, chunk_size)
        buf = src_f.read(n)
        if len(buf) != n:
            raise EOFError(f"Short read at {src_off}: expected {n}, got {len(buf)}")
        dst_f.write(buf)
        if do_crc:
            crc = zlib.crc32(buf, crc)
        rem -= n
    return crc


def repack_in_place(model_dir: str, dry_run: bool, verify: bool) -> int:
    expert_shards, layers = discover_expert_shards(model_dir)
    n_experts, mat_bytes = validate_layout(layers)
    expert_stride = 3 * mat_bytes
    layer_bytes = n_experts * expert_stride
    plan = plan_shard_assignment(expert_shards, layers)

    print(f"Found {len(layers)} MXFP4 MoE layers, {n_experts} experts/layer")
    print(f"Per-matrix bytes : {mat_bytes:,} B ({mat_bytes // PAGE_SIZE} x 4 KiB pages, rem4K = {mat_bytes % PAGE_SIZE})")
    print(f"Per-expert stride: {expert_stride:,} B ({expert_stride / (1024**2):.4f} MiB, {expert_stride // PAGE_SIZE} x 4 KiB pages)")
    print(f"Per-layer bytes  : {layer_bytes:,} B ({layer_bytes / (1024**3):.4f} GiB)")

    shard_set = {p: i for i, (p, _) in enumerate(plan)}
    target_shard_of_layer: Dict[int, int] = {}
    for idx, (_, llist) in enumerate(plan):
        for il in llist:
            target_shard_of_layer[il] = idx

    # Identify spills: matrices residing in an earlier shard than their target shard (must be saved before old shard is replaced),
    # OR matrices residing in a later shard than their target shard (must be read before writing target shard - safe because later shard isn't overwritten yet!).
    forward_spills: Dict[int, List[Tuple[int, str]]] = {}  # source_shard_idx -> [(il, kind)]
    for il, entry in layers.items():
        tgt = target_shard_of_layer[il]
        for kind in ("gate", "up", "down"):
            src_idx = shard_set[entry[kind][0]]
            if src_idx < tgt:
                forward_spills.setdefault(src_idx, []).append((il, kind))

    max_shard_bytes = max(len(ll) * layer_bytes + PAGE_SIZE for _, ll in plan)
    spill_bytes = sum(len(v) * n_experts * mat_bytes for v in forward_spills.values())
    print("\nShard repack plan:")
    for idx, (spath, llist) in enumerate(plan):
        sz = len(llist) * layer_bytes
        print(f"  [{idx}] {os.path.basename(spath)}: layers {llist[0]}..{llist[-1]} ({len(llist)} layers, {sz / (1024**3):.2f} GiB)")
    print(f"\nBoundary spills staged forward: {spill_bytes / (1024**3):.2f} GiB")
    print(f"Estimated peak temp disk space: {(max_shard_bytes + spill_bytes) / (1024**3):.2f} GiB")

    if dry_run:
        print("\n[dry-run] Validation passed. No files modified.")
        return 0

    tmp_dir = os.path.join(model_dir, ".repack_tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    staged_files: Dict[Tuple[int, str], str] = {}
    expected_crcs: Dict[Tuple[int, str], int] = {}
    manifest_layers: Dict[str, dict] = {}

    # Keep split metadata consistent across shards
    for idx, (spath, llist) in enumerate(plan):
        orig_meta = read_gguf_meta(spath)

        # 1. Stage any matrices in THIS shard needed by LATER shards
        if idx in forward_spills:
            with open(spath, "rb") as sf:
                for il, kind in forward_spills[idx]:
                    _, tinfo, data_off = layers[il][kind]
                    tmp_mat = os.path.join(tmp_dir, f"blk{il}_{kind}.bin")
                    print(f"  Staging blk.{il}.{kind} -> {os.path.basename(tmp_mat)} ({tinfo.nbytes / (1024**3):.2f} GiB)...")
                    with open(tmp_mat, "wb") as tf:
                        crc = copy_slice(sf, data_off + tinfo.offset, tf, tinfo.nbytes, do_crc=verify)
                    staged_files[(il, kind)] = tmp_mat
                    if verify:
                        expected_crcs[(il, kind)] = crc

        # 2. Build header for new repacked shard
        new_kvs: List[Tuple[str, int, object]] = []
        seen_align = False
        seen_tensor_cnt = False
        for k, vt, val in orig_meta.kvs:
            if k == "general.alignment":
                new_kvs.append((k, GGUF_TYPE_UINT32, PAGE_SIZE))
                seen_align = True
            elif k == "split.tensors.count":
                new_kvs.append((k, vt, len(llist)))
                seen_tensor_cnt = True
            else:
                new_kvs.append((k, vt, val))
        if not seen_align:
            new_kvs.append(("general.alignment", GGUF_TYPE_UINT32, PAGE_SIZE))
        if not seen_tensor_cnt:
            new_kvs.append(("split.tensors.count", GGUF_TYPE_UINT32, len(llist)))
        new_kvs.append(("deepseek41.mxfp4_contig", GGUF_TYPE_BOOL, True))

        # Representative dims for [5120, 2304, 3, 384] in MXFP4
        _, gate_t0, _ = layers[llist[0]]["gate"]
        ne0, ne1 = gate_t0.dims[0], gate_t0.dims[1]
        new_tensors: List[GGUFTensorInfo] = []
        rel_off = 0
        for il in llist:
            new_tensors.append(
                GGUFTensorInfo(
                    name=f"blk.{il}.ffn_gud_exps.weight",
                    dims=[ne0, ne1, 3, n_experts],
                    ttype=GGML_TYPE_MXFP4,
                    offset=rel_off,
                    nbytes=layer_bytes,
                )
            )
            rel_off += layer_bytes

        hdr_bytes, data_offset = build_gguf_header(new_kvs, new_tensors, alignment=PAGE_SIZE)
        assert data_offset % PAGE_SIZE == 0

        # 3. Write new interleaved shard to temporary file
        new_shard_tmp = spath + ".repack_tmp"
        print(f"  Packing shard {idx}: {os.path.basename(spath)} ({len(llist)} layers)...")
        with open(new_shard_tmp, "wb") as out_f:
            out_f.write(hdr_bytes)
            for li, il in enumerate(llist):
                entry = layers[il]
                srcs: Dict[str, Tuple[object, int]] = {}
                opened = []
                try:
                    for kind in ("gate", "up", "down"):
                        if (il, kind) in staged_files:
                            fobj = open(staged_files[(il, kind)], "rb", buffering=0)
                            opened.append(fobj)
                            srcs[kind] = (fobj, 0)
                        else:
                            src_path, tinfo, src_data_off = entry[kind]
                            fobj = open(src_path, "rb", buffering=0)
                            opened.append(fobj)
                            srcs[kind] = (fobj, src_data_off + tinfo.offset)

                    for e in range(n_experts):
                        for kind in ("gate", "up", "down"):
                            fobj, base_off = srcs[kind]
                            fobj.seek(base_off + e * mat_bytes)
                            rem = mat_bytes
                            while rem > 0:
                                chunk = fobj.read(rem)
                                if not chunk:
                                    raise EOFError(f"Unexpected EOF reading blk.{il}.{kind} expert {e}")
                                out_f.write(chunk)
                                rem -= len(chunk)
                finally:
                    for fobj in opened:
                        fobj.close()

                manifest_layers[str(il)] = {
                    "shard": os.path.basename(spath),
                    "file_offset": data_offset + new_tensors[li].offset,
                    "n_experts": n_experts,
                    "expert_stride": expert_stride,
                    "gate_offset": 0,
                    "up_offset": mat_bytes,
                    "down_offset": 2 * mat_bytes,
                    "matrix_bytes": mat_bytes,
                    "rem4k": (data_offset + new_tensors[li].offset) % PAGE_SIZE,
                }

        # 4. Optional spot-check verification before overwriting old shard
        if verify:
            with open(new_shard_tmp, "rb") as nf:
                for li, il in enumerate(llist):
                    info = manifest_layers[str(il)]
                    # Spot-check expert 0 and last expert against sources
                    for e in (0, n_experts - 1):
                        for k_idx, kind in enumerate(("gate", "up", "down")):
                            nf.seek(info["file_offset"] + e * expert_stride + k_idx * mat_bytes)
                            got_sample = nf.read(4096)
                            if (il, kind) in staged_files:
                                with open(staged_files[(il, kind)], "rb") as sf:
                                    sf.seek(e * mat_bytes)
                                    exp_sample = sf.read(4096)
                            else:
                                sp, ti, doff = layers[il][kind]
                                with open(sp, "rb") as sf:
                                    sf.seek(doff + ti.offset + e * mat_bytes)
                                    exp_sample = sf.read(4096)
                            if got_sample != exp_sample:
                                raise RuntimeError(f"Verification mismatch at blk.{il} exp {e} {kind}")

        # 5. Clean up staged spill files consumed by this shard and replace old shard atomically
        for il in llist:
            for kind in ("gate", "up", "down"):
                st = staged_files.pop((il, kind), None)
                if st and os.path.exists(st):
                    os.remove(st)
        os.replace(new_shard_tmp, spath)
        print(f"  Replaced {os.path.basename(spath)} (data_offset={data_offset}, rem4K={data_offset % PAGE_SIZE})")

    if os.path.isdir(tmp_dir) and not os.listdir(tmp_dir):
        os.rmdir(tmp_dir)

    # Update split.tensors.count in Shard 1 (merging 3 tensors -> 1 per layer reduces total tensor count by 2 * n_layers)
    shard1_list = sorted(glob.glob(os.path.join(model_dir, "*-00001-of-*.gguf")))
    if shard1_list:
        s1_path = shard1_list[0]
        key_bytes = b"split.tensors.count"
        with open(s1_path, "r+b") as s1f:
            hdr = s1f.read(4 * 1024 * 1024)
            pos = hdr.find(key_bytes)
            if pos >= 8:
                klen = struct.unpack_from("<Q", hdr, pos - 8)[0]
                vtype = struct.unpack_from("<I", hdr, pos + len(key_bytes))[0]
                if klen == len(key_bytes) and vtype == GGUF_TYPE_INT32:
                    old_cnt = struct.unpack_from("<i", hdr, pos + len(key_bytes) + 4)[0]
                    new_cnt = old_cnt - 2 * len(layers)
                    s1f.seek(pos + len(key_bytes) + 4)
                    s1f.write(struct.pack("<i", new_cnt))
                    print(f"  Updated {os.path.basename(s1_path)} split.tensors.count: {old_cnt} -> {new_cnt}")

    manifest_path = os.path.join(model_dir, "mxfp4_contig_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump(
            {
                "format": "mxfp4_gud_contig_v1",
                "page_size": PAGE_SIZE,
                "n_layers": len(layers),
                "n_experts": n_experts,
                "matrix_bytes": mat_bytes,
                "expert_stride": expert_stride,
                "layers": manifest_layers,
            },
            mf,
            indent=2,
        )
    print(f"\nContiguous MXFP4 repack complete. Manifest written to {manifest_path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="In-place shard-by-shard contiguous MXFP4 expert repacker")
    ap.add_argument("model_dir", help="Directory containing DeepSeek-V4.1 UD-Q4_K_XL GGUF shards")
    ap.add_argument("--in-place", action="store_true", help="Repack shards 00002..00007 in place")
    ap.add_argument("--dry-run", action="store_true", help="Validate layout and print shard plan without modifying files")
    ap.add_argument("--verify", action="store_true", default=True, help="Spot-verify repacked shards before replacing (default: true)")
    ap.add_argument("--no-verify", action="store_false", dest="verify", help="Skip spot-check verification")
    args = ap.parse_args()

    if not args.in_place and not args.dry_run:
        ap.error("Specify --in-place or --dry-run")

    return repack_in_place(args.model_dir, dry_run=args.dry_run, verify=args.verify)


if __name__ == "__main__":
    sys.exit(main())
