#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import pandas as pd
import yaml


DEFAULT_REFERENCE_DATASET = (
    Path("/data/qc/dlrm/ORT/single_op_stage1_mlp/artifacts/latest/dataset_all_78910_nodrop/dataset_full.csv")
)
DEFAULT_OUTPUT_CONFIG = Path("/data/qc/dlrm/ORT/CPU_Perf_Model/configs/standalone_op_sweep.merge_ready.yaml")

NON_OVERLAP_BATCH_VALUES = [
    32,
    64,
    96,
    128,
    160,
    192,
    224,
    256,
    320,
    384,
    448,
    512,
    640,
    768,
    896,
    960,
    2112,
    2304,
    2560,
    2816,
    3072,
    3584,
    4096,
]
NON_OVERLAP_NIP_VALUES = [
    8,
    16,
    24,
    32,
    48,
    64,
    96,
    128,
    192,
    256,
    384,
    512,
    640,
    768,
    896,
    960,
    2304,
    2560,
    3072,
    4096,
]
SHAPE_MID_VALUES = [2, 4, 8, 12, 16, 24, 32]
MAT_N_VALUES = [16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536]
GATHER_TABLE_SIZES = [2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144]
GATHER_DIMS = [16, 32, 64, 96, 128, 192, 256, 384, 512]
PER_OP_TARGETS = {
    "Add": 192,
    "Mul": 192,
    "Relu": 192,
    "Sigmoid": 192,
    "MatMul": 256,
    "Gemm": 256,
    "Concat": 192,
    "Transpose": 192,
    "Flatten": 192,
    "Reshape": 192,
    "Unsqueeze": 192,
    "Shape": 192,
    "ReduceSum": 192,
    "Gather": 256,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a merge-ready standalone sweep config.")
    parser.add_argument("--reference-dataset", default=str(DEFAULT_REFERENCE_DATASET))
    parser.add_argument("--output-config", default=str(DEFAULT_OUTPUT_CONFIG))
    return parser.parse_args()


def load_overlap_pairs(path: Path) -> set[tuple[int, int]]:
    df = pd.read_csv(path, usecols=["batch_size", "num_indices_per_lookup"])
    return {
        (int(batch_size), int(nip))
        for batch_size, nip in df.dropna().drop_duplicates().itertuples(index=False, name=None)
    }


def keep_non_overlap(items: list[dict], overlap_pairs: set[tuple[int, int]]) -> list[dict]:
    kept: list[dict] = []
    for item in items:
        pair = (int(item["batch_size"]), int(item["num_indices_per_lookup"]))
        if pair not in overlap_pairs:
            kept.append(item)
    return kept


def stable_dedup(items: list[dict]) -> list[dict]:
    seen: set[str] = set()
    deduped: list[dict] = []
    for item in items:
        key = json.dumps(item, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)
    return deduped


def evenly_sample(items: list[dict], limit: int) -> list[dict]:
    if len(items) <= limit:
        return items
    if limit <= 0:
        return []
    if limit == 1:
        return [items[0]]
    step = (len(items) - 1) / float(limit - 1)
    sampled: list[dict] = []
    seen: set[str] = set()
    for idx in range(limit):
        item = items[round(idx * step)]
        key = json.dumps(item, sort_keys=True)
        if key not in seen:
            seen.add(key)
            sampled.append(item)
    if len(sampled) < limit:
        for item in items:
            key = json.dumps(item, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            sampled.append(item)
            if len(sampled) >= limit:
                break
    return sampled[:limit]


def finalize(items: list[dict], overlap_pairs: set[tuple[int, int]], limit: int) -> list[dict]:
    return evenly_sample(stable_dedup(keep_non_overlap(items, overlap_pairs)), limit)


def build_binary_candidates() -> list[dict]:
    candidates: list[dict] = []
    batch_values = NON_OVERLAP_BATCH_VALUES
    nip_values = NON_OVERLAP_NIP_VALUES
    mids = SHAPE_MID_VALUES

    for batch_size, nip in product(batch_values, nip_values):
        candidates.append({"batch_size": batch_size, "num_indices_per_lookup": nip, "lhs_shape": [batch_size, nip], "rhs_shape": [batch_size, nip]})
        candidates.append({"batch_size": batch_size, "num_indices_per_lookup": nip, "lhs_shape": [batch_size, nip], "rhs_shape": [1, nip]})
        candidates.append({"batch_size": batch_size, "num_indices_per_lookup": nip, "lhs_shape": [batch_size, nip], "rhs_shape": [batch_size, 1]})
    for batch_size, nip, mid in product(batch_values, nip_values[:14], mids):
        candidates.append({"batch_size": batch_size, "num_indices_per_lookup": nip, "lhs_shape": [batch_size, mid, nip], "rhs_shape": [1, mid, nip]})
        candidates.append({"batch_size": batch_size, "num_indices_per_lookup": nip, "lhs_shape": [batch_size, mid, nip], "rhs_shape": [batch_size, 1, nip]})
    for batch_size, nip, mid0, mid1 in product(batch_values[:16], nip_values[:12], mids[:5], mids[2:]):
        candidates.append({"batch_size": batch_size, "num_indices_per_lookup": nip, "lhs_shape": [batch_size, mid0, mid1, nip], "rhs_shape": [1, mid0, 1, nip]})
        candidates.append({"batch_size": batch_size, "num_indices_per_lookup": nip, "lhs_shape": [batch_size, mid0, mid1, nip], "rhs_shape": [batch_size, 1, mid1, 1]})
    for batch_size, nip, mid0, mid1, mid2 in product(batch_values[:10], nip_values[:10], mids[:4], mids[1:5], mids[:3]):
        candidates.append({"batch_size": batch_size, "num_indices_per_lookup": nip, "lhs_shape": [batch_size, mid0, mid1, mid2, nip], "rhs_shape": [1, mid0, 1, mid2, nip]})
    return candidates


def build_unary_shape_candidates() -> list[dict]:
    candidates: list[dict] = []
    batch_values = NON_OVERLAP_BATCH_VALUES
    nip_values = NON_OVERLAP_NIP_VALUES
    mids = SHAPE_MID_VALUES

    for batch_size, nip in product(batch_values, nip_values):
        candidates.append({"batch_size": batch_size, "num_indices_per_lookup": nip, "shape": [batch_size, nip]})
    for batch_size, nip, mid in product(batch_values, nip_values[:14], mids):
        candidates.append({"batch_size": batch_size, "num_indices_per_lookup": nip, "shape": [batch_size, mid, nip]})
    for batch_size, nip, mid0, mid1 in product(batch_values[:18], nip_values[:12], mids[:5], mids[2:]):
        candidates.append({"batch_size": batch_size, "num_indices_per_lookup": nip, "shape": [batch_size, mid0, mid1, nip]})
    for batch_size, nip, mid0, mid1, mid2 in product(batch_values[:10], nip_values[:10], mids[:4], mids[1:5], mids[:3]):
        candidates.append({"batch_size": batch_size, "num_indices_per_lookup": nip, "shape": [batch_size, mid0, mid1, mid2, nip]})
    return candidates


def build_matmul_candidates() -> list[dict]:
    candidates: list[dict] = []
    m_values = NON_OVERLAP_BATCH_VALUES
    k_values = NON_OVERLAP_NIP_VALUES
    n_values = MAT_N_VALUES
    for m, k, n in product(m_values, k_values, n_values):
        candidates.append({"batch_size": m, "num_indices_per_lookup": k, "m": m, "k": k, "n": n})
    return candidates


def build_concat_candidates() -> list[dict]:
    candidates: list[dict] = []
    batch_values = NON_OVERLAP_BATCH_VALUES
    nip_values = NON_OVERLAP_NIP_VALUES
    mids = SHAPE_MID_VALUES
    for batch_size, nip, axis in product(batch_values, nip_values[:14], [1]):
        candidates.append({"batch_size": batch_size, "num_indices_per_lookup": nip, "left_shape": [batch_size, nip], "right_shape": [batch_size, max(1, nip // 2)], "axis": axis})
    for batch_size, nip, mid in product(batch_values[:18], nip_values[:12], mids):
        candidates.append({"batch_size": batch_size, "num_indices_per_lookup": nip, "left_shape": [batch_size, mid, nip], "right_shape": [batch_size, mid, max(1, nip // 2)], "axis": 2})
        candidates.append({"batch_size": batch_size, "num_indices_per_lookup": nip, "left_shape": [batch_size, mid, nip], "right_shape": [batch_size, max(1, mid // 2), nip], "axis": 1})
    for batch_size, nip, mid0, mid1 in product(batch_values[:12], nip_values[:10], mids[:5], mids[2:]):
        candidates.append({"batch_size": batch_size, "num_indices_per_lookup": nip, "left_shape": [batch_size, mid0, mid1, nip], "right_shape": [batch_size, mid0, mid1, max(1, nip // 2)], "axis": 3})
        candidates.append({"batch_size": batch_size, "num_indices_per_lookup": nip, "left_shape": [batch_size, mid0, mid1, nip], "right_shape": [batch_size, mid0, max(1, mid1 // 2), nip], "axis": 2})
    return candidates


def build_transpose_candidates() -> list[dict]:
    candidates: list[dict] = []
    perms_by_rank = {
        2: [[1, 0]],
        3: [[1, 0, 2], [2, 1, 0]],
        4: [[0, 2, 3, 1], [3, 2, 1, 0], [1, 3, 0, 2]],
        5: [[0, 3, 1, 4, 2], [4, 2, 1, 3, 0]],
    }
    for item in build_unary_shape_candidates():
        rank = len(item["shape"])
        for perm in perms_by_rank.get(rank, []):
            candidates.append({
                "batch_size": item["batch_size"],
                "num_indices_per_lookup": item["num_indices_per_lookup"],
                "shape": item["shape"],
                "perm": perm,
            })
    return candidates


def build_flatten_candidates() -> list[dict]:
    candidates: list[dict] = []
    for item in build_unary_shape_candidates():
        rank = len(item["shape"])
        for axis in range(1, rank + 1):
            candidates.append({
                "batch_size": item["batch_size"],
                "num_indices_per_lookup": item["num_indices_per_lookup"],
                "shape": item["shape"],
                "axis": axis,
            })
    return candidates


def build_reshape_candidates() -> list[dict]:
    candidates: list[dict] = []
    for item in build_unary_shape_candidates():
        shape = item["shape"]
        rank = len(shape)
        if rank < 2:
            continue
        total = 1
        for dim in shape:
            total *= dim
        target_shapes: list[list[int]] = []
        target_shapes.append([shape[0], total // shape[0]])
        if rank >= 3 and total % (shape[0] * shape[-1]) == 0:
            target_shapes.append([shape[0], total // (shape[0] * shape[-1]), shape[-1]])
        if rank >= 4 and total % (shape[0] * shape[1]) == 0:
            target_shapes.append([shape[0], shape[1], total // (shape[0] * shape[1])])
        for target_shape in target_shapes:
            candidates.append({
                "batch_size": item["batch_size"],
                "num_indices_per_lookup": item["num_indices_per_lookup"],
                "input_shape": shape,
                "target_shape": target_shape,
            })
    return candidates


def build_unsqueeze_candidates() -> list[dict]:
    candidates: list[dict] = []
    for item in build_unary_shape_candidates():
        shape = item["shape"]
        rank = len(shape)
        axis_options = [[0], [rank], [1] if rank >= 1 else [0]]
        if rank >= 2:
            axis_options.append([1, rank + 1])
        for axes in axis_options:
            candidates.append({
                "batch_size": item["batch_size"],
                "num_indices_per_lookup": item["num_indices_per_lookup"],
                "input_shape": shape,
                "axes": axes,
            })
    return candidates


def build_reducesum_candidates() -> list[dict]:
    candidates: list[dict] = []
    for item in build_unary_shape_candidates():
        shape = item["shape"]
        rank = len(shape)
        axis_sets: list[list[int]] = []
        if rank >= 2:
            axis_sets.append([1])
        if rank >= 3:
            axis_sets.append([1, 2])
            axis_sets.append([0, rank - 1])
        if rank >= 4:
            axis_sets.append([2, 3])
        if rank >= 5:
            axis_sets.append([1, 3, 4])
        for axes in axis_sets:
            for keepdims in [0, 1]:
                candidates.append({
                    "batch_size": item["batch_size"],
                    "num_indices_per_lookup": item["num_indices_per_lookup"],
                    "input_shape": shape,
                    "axes": axes,
                    "keepdims": keepdims,
                })
    return candidates


def build_gather_candidates() -> list[dict]:
    candidates: list[dict] = []
    for table_size, dim, batch_size, lookup_count in product(
        GATHER_TABLE_SIZES,
        GATHER_DIMS,
        NON_OVERLAP_BATCH_VALUES,
        NON_OVERLAP_NIP_VALUES,
    ):
        candidates.append({
            "batch_size": batch_size,
            "num_indices_per_lookup": lookup_count,
            "table_size": table_size,
            "dim": dim,
            "lookup_count": lookup_count,
        })
    return candidates


def main() -> None:
    args = parse_args()
    reference_dataset = Path(args.reference_dataset).resolve()
    output_config = Path(args.output_config).resolve()
    overlap_pairs = load_overlap_pairs(reference_dataset)

    binary = finalize(build_binary_candidates(), overlap_pairs, PER_OP_TARGETS["Add"])
    unary = finalize(build_unary_shape_candidates(), overlap_pairs, PER_OP_TARGETS["Relu"])
    matmul = finalize(build_matmul_candidates(), overlap_pairs, PER_OP_TARGETS["MatMul"])
    concat = finalize(build_concat_candidates(), overlap_pairs, PER_OP_TARGETS["Concat"])
    transpose = finalize(build_transpose_candidates(), overlap_pairs, PER_OP_TARGETS["Transpose"])
    flatten = finalize(build_flatten_candidates(), overlap_pairs, PER_OP_TARGETS["Flatten"])
    reshape = finalize(build_reshape_candidates(), overlap_pairs, PER_OP_TARGETS["Reshape"])
    unsqueeze = finalize(build_unsqueeze_candidates(), overlap_pairs, PER_OP_TARGETS["Unsqueeze"])
    reducesum = finalize(build_reducesum_candidates(), overlap_pairs, PER_OP_TARGETS["ReduceSum"])
    gather = finalize(build_gather_candidates(), overlap_pairs, PER_OP_TARGETS["Gather"])

    config = {
        "version": 1,
        "meta": {
            "generated_by": "generate_merge_ready_standalone_config.py",
            "reference_dataset": str(reference_dataset),
            "excluded_overlap_pair_count": len(overlap_pairs),
            "target_counts": PER_OP_TARGETS,
        },
        "ops": {
            "Add": {"shape_pairs": [{"lhs_shape": item["lhs_shape"], "rhs_shape": item["rhs_shape"]} for item in binary]},
            "Mul": {"shape_pairs": [{"lhs_shape": item["lhs_shape"], "rhs_shape": item["rhs_shape"]} for item in binary]},
            "Relu": {"shapes": [item["shape"] for item in unary]},
            "Sigmoid": {"shapes": [item["shape"] for item in unary]},
            "MatMul": {"dims": [{"m": item["m"], "k": item["k"], "n": item["n"]} for item in matmul]},
            "Gemm": {
                "dims": [{"m": item["m"], "k": item["k"], "n": item["n"]} for item in matmul],
                "transb_values": [0, 1],
            },
            "Concat": {
                "configs": [
                    {"left_shape": item["left_shape"], "right_shape": item["right_shape"], "axis": item["axis"]}
                    for item in concat
                ],
                "input_counts": [2, 3],
            },
            "Transpose": {"configs": [{"shape": item["shape"], "perm": item["perm"]} for item in transpose]},
            "Flatten": {"configs": [{"shape": item["shape"], "axis": item["axis"]} for item in flatten]},
            "Reshape": {
                "configs": [
                    {"input_shape": item["input_shape"], "target_shape": item["target_shape"]}
                    for item in reshape
                ]
            },
            "Unsqueeze": {
                "configs": [{"input_shape": item["input_shape"], "axes": item["axes"]} for item in unsqueeze]
            },
            "Shape": {"shapes": [item["shape"] for item in unary]},
            "ReduceSum": {
                "configs": [
                    {"input_shape": item["input_shape"], "axes": item["axes"], "keepdims": item["keepdims"]}
                    for item in reducesum
                ]
            },
            "Gather": {
                "configs": [
                    {
                        "table_size": item["table_size"],
                        "dim": item["dim"],
                        "batch_size": item["batch_size"],
                        "lookup_count": item["lookup_count"],
                    }
                    for item in gather
                ]
            },
        },
    }

    output_config.parent.mkdir(parents=True, exist_ok=True)
    output_config.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    base_combo_count = (
        len(config["ops"]["Add"]["shape_pairs"])
        + len(config["ops"]["Mul"]["shape_pairs"])
        + len(config["ops"]["Relu"]["shapes"])
        + len(config["ops"]["Sigmoid"]["shapes"])
        + len(config["ops"]["MatMul"]["dims"])
        + len(config["ops"]["Gemm"]["dims"]) * len(config["ops"]["Gemm"]["transb_values"])
        + len(config["ops"]["Concat"]["configs"]) * len(config["ops"]["Concat"]["input_counts"])
        + len(config["ops"]["Transpose"]["configs"])
        + len(config["ops"]["Flatten"]["configs"])
        + len(config["ops"]["Reshape"]["configs"])
        + len(config["ops"]["Unsqueeze"]["configs"])
        + len(config["ops"]["Shape"]["shapes"])
        + len(config["ops"]["ReduceSum"]["configs"])
        + len(config["ops"]["Gather"]["configs"])
    )
    print(
        json.dumps(
            {
                "output_config": str(output_config),
                "reference_dataset": str(reference_dataset),
                "excluded_overlap_pairs": len(overlap_pairs),
                "per_op_counts": {
                    "Add": len(config["ops"]["Add"]["shape_pairs"]),
                    "Mul": len(config["ops"]["Mul"]["shape_pairs"]),
                    "Relu": len(config["ops"]["Relu"]["shapes"]),
                    "Sigmoid": len(config["ops"]["Sigmoid"]["shapes"]),
                    "MatMul": len(config["ops"]["MatMul"]["dims"]),
                    "Gemm_dims": len(config["ops"]["Gemm"]["dims"]),
                    "Concat_configs": len(config["ops"]["Concat"]["configs"]),
                    "Transpose_configs": len(config["ops"]["Transpose"]["configs"]),
                    "Flatten_configs": len(config["ops"]["Flatten"]["configs"]),
                    "Reshape_configs": len(config["ops"]["Reshape"]["configs"]),
                    "Unsqueeze_configs": len(config["ops"]["Unsqueeze"]["configs"]),
                    "Shape": len(config["ops"]["Shape"]["shapes"]),
                    "ReduceSum_configs": len(config["ops"]["ReduceSum"]["configs"]),
                    "Gather_configs": len(config["ops"]["Gather"]["configs"]),
                },
                "estimated_base_combos_without_threads": base_combo_count,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
