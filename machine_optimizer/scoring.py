from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from cpu_perf_model import hardware_config, pipeline_runner, single_fair
from cpu_perf_model.analytical import build_analytical_features
from cpu_perf_model.classed import build_classed_dataset

from .candidate_space import candidate_digest, candidate_label
from .constraints import evaluate_constraints
from .contracts import RuntimePaths
from .host_aggregation import aggregate_host_metrics


class CandidateScorer:
    def __init__(
        self,
        *,
        runtime_paths: RuntimePaths,
        design_space: dict[str, Any],
        price_sheet: dict[str, float],
        force: bool = False,
    ) -> None:
        self.runtime_paths = runtime_paths
        self.design_space = design_space
        self.price_sheet = price_sheet
        self.force = force
        self.base_dataset_df = build_classed_dataset.load_dataset(runtime_paths.dataset_root)
        self.raw_dataset_df = self.base_dataset_df
        self.analytical_params = json.loads(runtime_paths.analytical_parameters_json.read_text(encoding="utf-8"))
        self.template_profile = yaml.safe_load(runtime_paths.template_profile.read_text(encoding="utf-8")) or {}
        # Shape parsing and operator feature engineering are hardware-invariant.
        # Cache them once so candidate scoring only recomputes hardware-sensitive columns.
        self.engineered_dataset_df = self._build_engineered_dataset(self.raw_dataset_df)
        self.refreshed_engineered_df = self._build_refreshed_engineered_columns(self.engineered_dataset_df)
        self._result_cache: dict[str, dict[str, Any]] = {}

    def _build_engineered_dataset(self, frame: pd.DataFrame) -> pd.DataFrame:
        base = build_analytical_features._drop_project_derived_columns(frame)
        return build_analytical_features.add_engineered_features(base)

    def _build_refreshed_engineered_columns(self, frame: pd.DataFrame) -> pd.DataFrame:
        columns = [
            "row_uid",
            "feat_lookup_count",
            "feat_output_elements_per_lookup",
            "feat_gemm_m",
            "feat_gemm_n",
            "feat_gemm_k",
            "feat_gemm_mac_count",
            "feat_gemm_bytes_per_mac",
        ]
        return frame[[column for column in columns if column in frame.columns]].copy()

    def _format_kib(self, value: float) -> str:
        integer = int(round(float(value)))
        return f"{integer}KiB"

    def _format_mib(self, value: float) -> str:
        integer = int(round(float(value)))
        return f"{integer}MiB"

    def _translate_profile_payload(self, candidate: dict[str, Any]) -> dict[str, Any]:
        profile = copy.deepcopy(self.template_profile)
        tile = candidate["numa_tile"]

        profile["profile_name"] = str(candidate.get("profile_name", "machine_optimizer_candidate"))
        profile.setdefault("scope", {})
        profile["scope"]["execution_scope"] = "single_numa"
        profile["scope"]["locality"] = "numa_local"

        profile.setdefault("core", {})
        profile["core"]["architecture"] = str(tile.get("architecture", "aarch64"))
        profile["core"]["vendor"] = str(tile.get("vendor", "HiSilicon"))
        profile["core"]["model_name"] = str(tile.get("model_name", "Kunpeng-920"))
        profile["core"]["sockets"] = 1
        profile["core"]["total_cores"] = int(tile["cores_per_tile"])
        profile["core"]["cores_per_socket"] = int(tile["cores_per_tile"])
        profile["core"]["threads_per_core"] = int(tile.get("threads_per_core", 1))
        profile["core"]["numa_nodes"] = 1
        profile["core"]["cores_per_die"] = int(tile["cores_per_tile"])
        profile["core"]["cpu_clock"] = f"{float(tile['cpu_clock_ghz']):.4g}GHz"

        profile.setdefault("cache", {})
        profile["cache"]["cacheline_bytes"] = int(tile.get("cacheline_bytes", 64))
        profile["cache"].setdefault("l1i", {})
        profile["cache"].setdefault("l1d", {})
        profile["cache"].setdefault("l2", {})
        profile["cache"].setdefault("l3_per_die", {})
        profile["cache"]["l1i"]["size"] = self._format_kib(tile.get("l1i_kib_per_core", tile["l1d_kib_per_core"]))
        profile["cache"]["l1d"]["size"] = self._format_kib(tile["l1d_kib_per_core"])
        profile["cache"]["l2"]["size"] = self._format_kib(tile["l2_kib_per_core"])
        profile["cache"]["l3_per_die"]["size"] = self._format_mib(tile["l3_mib_per_tile"])
        profile["cache"]["l1i"]["shared_by_cpus"] = 1
        profile["cache"]["l1d"]["shared_by_cpus"] = 1
        profile["cache"]["l2"]["shared_by_cpus"] = 1
        profile["cache"]["l3_per_die"]["shared_by_cpus"] = int(tile["cores_per_tile"])
        profile["cache"]["l1i"]["tag_latency_cycles"] = int(tile["l1_latency_cycles"])
        profile["cache"]["l1i"]["data_latency_cycles"] = int(tile["l1_latency_cycles"])
        profile["cache"]["l1i"]["response_latency_cycles"] = int(tile["l1_latency_cycles"])
        profile["cache"]["l1d"]["tag_latency_cycles"] = int(tile["l1_latency_cycles"])
        profile["cache"]["l1d"]["data_latency_cycles"] = int(tile["l1_latency_cycles"])
        profile["cache"]["l1d"]["response_latency_cycles"] = int(tile["l1_latency_cycles"])
        profile["cache"]["l2"]["tag_latency_cycles"] = int(tile["l2_latency_cycles"])
        profile["cache"]["l2"]["data_latency_cycles"] = int(tile["l2_latency_cycles"])
        profile["cache"]["l2"]["response_latency_cycles"] = int(tile["l2_latency_cycles"])
        profile["cache"]["l3_per_die"]["tag_latency_cycles"] = int(tile["l3_latency_cycles"])
        profile["cache"]["l3_per_die"]["data_latency_cycles"] = int(tile["l3_latency_cycles"])
        profile["cache"]["l3_per_die"]["response_latency_cycles"] = int(tile["l3_latency_cycles"])

        profile.setdefault("memory", {})
        profile["memory"]["numa_nodes"] = 1
        profile["memory"]["bandwidth_gb_s_per_socket"] = float(tile["memory_bandwidth_gb_s"])
        profile["memory"]["bandwidth_gb_s_total"] = float(tile["memory_bandwidth_gb_s"])
        profile["memory"]["local_mem_delay_ns"] = float(tile["memory_latency_ns"])
        profile["memory"]["remote_mem_delay_ns"] = float(tile.get("remote_memory_latency_ns", tile["memory_latency_ns"]))

        profile.setdefault("pipeline", {})
        for width_name in ["fetch_width", "decode_width", "rename_width", "dispatch_width", "issue_width", "wb_width", "commit_width"]:
            profile["pipeline"][width_name] = int(tile["pipeline_width"])

        profile.setdefault("instruction", {})
        profile["instruction"]["simd_width_bits"] = int(tile["simd_width_bits"])
        profile["instruction"].setdefault("fp_latency_cycles", {})
        profile["instruction"]["fp_latency_cycles"]["vector_sp_add"] = float(
            tile.get("fp_latency_cycles_vector_sp_add", 5.0)
        )
        return profile

    def _write_hardware_profile(self, candidate: dict[str, Any], candidate_dir: Path) -> Path:
        hardware_dir = candidate_dir / "hardware"
        hardware_dir.mkdir(parents=True, exist_ok=True)
        payload = self._translate_profile_payload(candidate)
        input_path = hardware_dir / "hardware_profile_input.yaml"
        input_path.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=False), encoding="utf-8")
        resolved_yaml_path, _ = hardware_config.materialize_hardware_profile(
            hardware_json_path=input_path,
            output_dir=hardware_dir,
        )
        if resolved_yaml_path is None:
            raise RuntimeError("Failed to materialize candidate hardware profile")
        return resolved_yaml_path

    def _export_analytical_features(self, hardware_profile_path: Path, candidate_dir: Path) -> tuple[Path, dict[str, Any]]:
        analytical_dir = candidate_dir / "analytical"
        analytical_dir.mkdir(parents=True, exist_ok=True)
        hardware_features = build_analytical_features.load_hardware_features(hardware_profile_path)
        rebuilt_df = build_analytical_features.add_operator_hardware_context(
            self.engineered_dataset_df,
            hardware_features=hardware_features,
        )
        rebuilt_df = build_analytical_features.add_analytical_hardware_software_features(rebuilt_df)
        rebuilt_df["op_class"] = rebuilt_df.get("op_type", pd.Series("", index=rebuilt_df.index)).map(
            build_analytical_features.resolve_op_class
        )
        heavy_df = build_analytical_features.prepare_heavy_prediction_frame(rebuilt_df)
        feature_df = build_analytical_features.add_calibrated_analytical_columns(
            rebuilt_df,
            heavy_df,
            self.analytical_params,
        )
        feature_csv = analytical_dir / "analytical_features_full.csv"
        feature_df.to_csv(feature_csv, index=False)

        deploy_dir = analytical_dir / "deploy"
        deploy_dir.mkdir(parents=True, exist_ok=True)
        deploy_json = deploy_dir / "full_data_parameters.json"
        deploy_json.write_text(json.dumps(self.analytical_params, indent=2, ensure_ascii=False), encoding="utf-8")

        manifest = {
            "dataset_root": str(self.runtime_paths.dataset_root),
            "hardware_profile_path": str(hardware_profile_path),
            "feature_csv": str(feature_csv),
            "deploy_parameters_json": str(deploy_json),
        }
        (analytical_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        return analytical_dir, manifest

    def _build_candidate_classed_dataset(self, analytical_dir: Path, candidate_dir: Path) -> tuple[Path, dict[str, Any]]:
        classed_dir = candidate_dir / "classed_data"
        classed_dir.mkdir(parents=True, exist_ok=True)
        datasets_dir = classed_dir / "datasets"
        datasets_dir.mkdir(parents=True, exist_ok=True)

        feature_branch = "with_analytical"
        branch_features = build_classed_dataset.resolve_branch_features(feature_branch)
        branch_categorical_features = tuple(build_classed_dataset.resolve_branch_categorical_features(feature_branch))
        model_group_order = build_classed_dataset.resolve_model_group_order(feature_branch)
        model_group_op_types = build_classed_dataset.resolve_model_group_op_types(feature_branch)

        merged = self.base_dataset_df.merge(
            self.refreshed_engineered_df,
            on="row_uid",
            how="left",
            validate="one_to_one",
            suffixes=("", "__refreshed"),
        )
        for column in [
            "feat_lookup_count",
            "feat_output_elements_per_lookup",
            "feat_gemm_m",
            "feat_gemm_n",
            "feat_gemm_k",
            "feat_gemm_mac_count",
            "feat_gemm_bytes_per_mac",
        ]:
            refreshed_column = f"{column}__refreshed"
            if refreshed_column in merged.columns:
                merged[column] = pd.to_numeric(merged[refreshed_column], errors="coerce").fillna(
                    pd.to_numeric(merged.get(column), errors="coerce")
                )
                merged = merged.drop(columns=[refreshed_column])

        static_thread_df = build_classed_dataset.build_static_thread_columns(merged)
        merged = merged.merge(
            static_thread_df,
            on="row_uid",
            how="left",
            validate="one_to_one",
            suffixes=("", "__resolved"),
        )
        if "inter_threads__resolved" in merged.columns:
            merged["inter_threads"] = pd.to_numeric(merged["inter_threads__resolved"], errors="coerce").fillna(
                pd.to_numeric(merged.get("inter_threads"), errors="coerce")
            )
            merged = merged.drop(columns=["inter_threads__resolved"])
        merged["inter_threads"] = pd.to_numeric(merged.get("inter_threads"), errors="coerce").fillna(1.0)
        merged["model_group"] = merged["op_type"].map(
            lambda op_type: build_classed_dataset.resolve_model_group(feature_branch, op_type)
        ).astype(str)

        analytical_df = build_classed_dataset.load_analytical_features(analytical_dir)
        merged = build_classed_dataset.attach_analytical_columns(merged, analytical_df)
        missing = int(merged["op_class"].isna().sum()) if "op_class" in merged.columns else len(merged)
        if missing > 0:
            raise RuntimeError(f"Analytical features are missing for {missing} rows")
        merged["op_class"] = merged["op_class"].fillna("mixed_balanced").astype(str)
        merged["ana_calib_family"] = merged["ana_calib_family"].fillna("not_used").astype(str)
        merged["ana_calib_superfamily"] = merged["ana_calib_superfamily"].fillna("not_used").astype(str)
        merged["ana_calib_regime"] = merged["ana_calib_regime"].fillna("not_used").astype(str)

        merged_path = classed_dir / "classed_dataset_full.csv"
        merged.to_csv(merged_path, index=False)

        model_group_summary: dict[str, Any] = {}
        op_type_class_map = dict(build_classed_dataset.dataset_summary_op_type_map(merged))
        op_type_model_group_map = {
            op_type: resolved_group
            for resolved_group, op_types in model_group_op_types.items()
            for op_type in op_types
        }

        for model_group in model_group_order:
            group_dir = datasets_dir / model_group
            group_dir.mkdir(parents=True, exist_ok=True)
            group_df = merged[merged["model_group"] == model_group].copy()
            group_df = group_df.sort_values("_source_order", kind="stable").reset_index(drop=True)
            for split_name in ["train", "val", "test"]:
                split_df = group_df[group_df["split"] == split_name].copy()
                split_df.to_csv(group_dir / f"{split_name}.csv", index=False)
            group_df.to_csv(group_dir / "dataset_full.csv", index=False)

            manifest = build_classed_dataset.feature_manifest_payload(model_group, feature_branch)
            manifest["op_type_class_map"] = op_type_class_map
            manifest["op_type_model_group_map"] = op_type_model_group_map
            manifest["feature_descriptions"] = {
                **{
                    key: build_classed_dataset.CLASSED_FEATURE_DESCRIPTIONS[key]
                    for key in branch_categorical_features
                    if key in build_classed_dataset.CLASSED_FEATURE_DESCRIPTIONS
                },
                **{
                    key: build_classed_dataset.CLASSED_FEATURE_DESCRIPTIONS[key]
                    for key in branch_features[model_group]
                    if key in build_classed_dataset.CLASSED_FEATURE_DESCRIPTIONS
                },
            }
            (group_dir / "feature_columns.json").write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

            model_group_summary[model_group] = {
                "class_dir": str(group_dir),
                "op_class": str(group_df["op_class"].iloc[0]) if not group_df.empty else "",
                "op_types": list(model_group_op_types.get(model_group, ())),
                "row_count": int(len(group_df)),
                "split_row_counts": {
                    split_name: int((group_df["split"] == split_name).sum())
                    for split_name in ["train", "val", "test"]
                },
                "numeric_features": list(branch_features[model_group]),
                "categorical_features": list(branch_categorical_features),
            }

        analytical_feature_descriptions: dict[str, str] = {}
        for key in [
            "ana_calib_total_us",
            "ana_calib_mem_us",
            "ana_calib_compute_us",
            "ana_calib_overhead_us",
            "ana_calib_family",
            "ana_calib_superfamily",
            "ana_calib_regime",
        ]:
            if key in build_classed_dataset.CLASSED_FEATURE_DESCRIPTIONS:
                analytical_feature_descriptions[key] = build_classed_dataset.CLASSED_FEATURE_DESCRIPTIONS[key]

        payload = {
            "input_data_dir": str(self.runtime_paths.dataset_root),
            "feature_branch": feature_branch,
            "analytical_enabled": True,
            "analytical_dir": str(analytical_dir),
            "output_dir": str(classed_dir),
            "baseline_compare_dir": str(build_classed_dataset.BASELINE_COMPARE_DIR),
            "routing_policy": "static_op_type",
            "op_type_class_map": op_type_class_map,
            "op_type_model_group_map": op_type_model_group_map,
            "shared_categorical_features": list(branch_categorical_features),
            "model_group_order": list(model_group_order),
            "per_model_group_numeric_features": {key: list(value) for key, value in branch_features.items()},
            "per_class_numeric_features": {key: list(value) for key, value in branch_features.items()},
            "feature_descriptions": build_classed_dataset.CLASSED_FEATURE_DESCRIPTIONS,
            "analytical_feature_descriptions": analytical_feature_descriptions,
            "merged_dataset_csv": str(merged_path),
            "model_groups": model_group_summary,
            "classes": model_group_summary,
        }
        (classed_dir / "dataset_summary.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        (classed_dir / "manifest.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return classed_dir, payload

    def _build_fair_dataset(self, classed_dir: Path, candidate_dir: Path) -> tuple[Path, dict[str, Any]]:
        fair_dir = candidate_dir / "fair_dataset"
        payload = single_fair.build_fair_single_dataset(
            classed_data_root=classed_dir,
            output_dir=fair_dir,
        )
        return fair_dir, payload

    def _run_inference(self, fair_dir: Path, candidate_dir: Path) -> dict[str, Any]:
        inference_dir = candidate_dir / "inference"
        payload = single_fair.infer_fair_single_model(
            model_root=self.runtime_paths.single_model_dir,
            input_csv=fair_dir / f"{self.runtime_paths.split}.csv",
            output_dir=inference_dir,
            provider=self.runtime_paths.provider,
            batch_size=self.runtime_paths.infer_batch_size,
        )
        return payload

    def _prepare_pipeline_artifact(self, classed_dir: Path, inference_dir: Path, candidate_dir: Path) -> Path:
        artifact_root = candidate_dir / "pipeline_artifact"
        combined_dir = artifact_root / "models" / "combined"
        combined_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(classed_dir / "classed_dataset_full.csv", artifact_root / "classed_dataset_full.csv")
        predictions_df = pd.read_csv(inference_dir / "predictions.csv", low_memory=False)
        prediction_columns = [
            column
            for column in ["row_uid", "case_id", "combo", "target_mode", "pred_us", "target_us", "abs_error_us", "ape"]
            if column in predictions_df.columns
        ]
        required_columns = {"row_uid", "case_id", "combo", "pred_us"}
        if not required_columns.issubset(prediction_columns):
            raise KeyError("predictions.csv must contain row_uid, case_id, combo, and pred_us for pipeline evaluation")
        predictions_df[prediction_columns].to_csv(
            combined_dir / f"combined_predictions_{self.runtime_paths.split}.csv",
            index=False,
        )
        manifest = {
            "classed_dataset_full_csv": str(artifact_root / "classed_dataset_full.csv"),
            "predictions_csv": str(combined_dir / f"combined_predictions_{self.runtime_paths.split}.csv"),
            "split": self.runtime_paths.split,
        }
        (artifact_root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        return artifact_root

    def _run_pipeline(self, artifact_root: Path, candidate_dir: Path) -> tuple[Path, dict[str, Any]]:
        pipeline_dir = candidate_dir / "pipeline"
        summary = pipeline_runner.run_pipeline_eval(
            artifact_root=artifact_root,
            ort_root=self.runtime_paths.ort_root,
            output_dir=pipeline_dir,
            split=self.runtime_paths.split,
        )
        return pipeline_dir, summary

    def score_candidate(
        self,
        candidate: dict[str, Any],
        *,
        run_dir: Path,
        assignment: dict[str, Any] | None = None,
        label: str | None = None,
    ) -> dict[str, Any]:
        candidate_id = candidate_digest(candidate)
        if candidate_id in self._result_cache:
            return self._result_cache[candidate_id]

        candidate_dir = run_dir / "work" / candidate_id
        summary_path = candidate_dir / "candidate_summary.json"
        if summary_path.exists() and not self.force:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
            self._result_cache[candidate_id] = payload
            return payload

        candidate_dir.mkdir(parents=True, exist_ok=True)
        resolved_candidate, derived, audit_rows, is_feasible = evaluate_constraints(
            candidate,
            design_space=self.design_space,
            price_sheet=self.price_sheet,
        )
        assignment = assignment or {}
        label = label or candidate_label(assignment)

        result: dict[str, Any] = {
            "candidate_id": candidate_id,
            "candidate_label": label,
            "assignment": assignment,
            "status": "filtered",
            "feasible": bool(is_feasible),
            "objective_value": None,
            "objective_metric": self.design_space["search"].objective_metric,
            "qps_tile_mean": None,
            "qps_host_mean": None,
            "actual_qps_host_mean": None,
            "predicted_combo_count": 0,
            "resolved_candidate": resolved_candidate,
            "resolved_derived": derived,
            "constraint_audit_rows": audit_rows,
            "artifacts": {},
        }

        (candidate_dir / "resolved_candidate.json").write_text(
            json.dumps(resolved_candidate, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        if not is_feasible:
            result["constraint_failures"] = [
                row["constraint_name"]
                for row in audit_rows
                if row["status"] == "failed"
            ]
            summary_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
            self._result_cache[candidate_id] = result
            return result

        try:
            hardware_profile_path = self._write_hardware_profile(resolved_candidate, candidate_dir)
            analytical_dir, analytical_manifest = self._export_analytical_features(hardware_profile_path, candidate_dir)
            classed_dir, classed_manifest = self._build_candidate_classed_dataset(analytical_dir, candidate_dir)
            fair_dir, fair_manifest = self._build_fair_dataset(classed_dir, candidate_dir)
            inference_payload = self._run_inference(fair_dir, candidate_dir)
            artifact_root = self._prepare_pipeline_artifact(classed_dir, candidate_dir / "inference", candidate_dir)
            pipeline_dir, pipeline_summary = self._run_pipeline(artifact_root, candidate_dir)

            full_combo_df = pd.read_csv(pipeline_dir / "full_combo_metrics.csv")
            full_combo_host_df, host_summary = aggregate_host_metrics(
                full_combo_df,
                replica_count=int(derived["replica_count"]),
                objective_metric=self.design_space["search"].objective_metric,
            )
            host_metrics_csv = pipeline_dir / "full_combo_host_metrics.csv"
            full_combo_host_df.to_csv(host_metrics_csv, index=False)

            result.update(
                {
                    "status": "scored",
                    "objective_value": float(host_summary["objective_value"]),
                    "qps_tile_mean": float(host_summary["qps_tile_mean"]),
                    "qps_host_mean": float(host_summary["qps_host_mean"]),
                    "actual_qps_host_mean": float(host_summary.get("actual_qps_host_mean")) if host_summary.get("actual_qps_host_mean") is not None else None,
                    "predicted_combo_count": int(host_summary["combo_count"]),
                    "artifacts": {
                        "hardware_profile_path": str(hardware_profile_path),
                        "analytical_dir": str(analytical_dir),
                        "classed_dir": str(classed_dir),
                        "fair_dataset_dir": str(fair_dir),
                        "pipeline_dir": str(pipeline_dir),
                        "full_combo_host_metrics_csv": str(host_metrics_csv),
                        "pipeline_summary_json": str(pipeline_dir / "summary.json"),
                    },
                    "analytical_manifest": analytical_manifest,
                    "classed_manifest": classed_manifest,
                    "fair_manifest": fair_manifest,
                    "inference_payload": inference_payload,
                    "pipeline_summary": pipeline_summary,
                    "host_summary": host_summary,
                    "constraint_failures": [],
                }
            )
        except Exception as exc:  # pragma: no cover - error path is still persisted for debugging.
            result.update(
                {
                    "status": "error",
                    "feasible": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "constraint_failures": [],
                }
            )

        summary_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        self._result_cache[candidate_id] = result
        return result
