"""Sync slow calibration test JSON artifacts into docs/reports/data/calibration_runs/.

Copies each <study>.json from --runs-dir to --dest-runs-dir, computes SHA-256,
verifies raw counts match docs/reports/data/calibration_studies.json (failing loudly
on missing artifacts or mismatched counts), and rewrites matching "source" fields.
Entries without a mapped artifact keep their existing "transcribed ... - not re-verified" label.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

REQUIRED_STUDY_FILES: tuple[str, ...] = (
    "d1_subgroup_b1b_clean_fp.json",
    "d1_noise_b2_clean_fp.json",
    "d1_noise_c3b_asymmetric_power.json",
    "d1_shift_c4b_tilt_power_fp.json",
    "d2_verifier_calibration.json",
    "d2_power_vs_vault_size.json",
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_tag(dest_path: Path, sha256_hex: str) -> str:
    return f"{dest_path.as_posix()} (sha256: {sha256_hex})"


def _check_count(
    label: str,
    actual_cnt: Any,
    actual_tot: Any,
    expected_cnt: int,
    expected_tot: int,
    mismatches: list[str] | None = None,
) -> None:
    if int(actual_cnt) != expected_cnt or int(actual_tot) != expected_tot:
        msg = (
            f"Count mismatch for {label}: artifact has {actual_cnt}/{actual_tot}, "
            f"calibration_studies.json has {expected_cnt}/{expected_tot}."
        )
        if mismatches is not None:
            mismatches.append(msg)
        else:
            raise ValueError(msg)


def collect_calibration_mismatches(
    *,
    runs_dir: Path = Path("data/calibration_runs"),
    calibration_json_path: Path = Path("docs/reports/data/calibration_studies.json"),
    required_files: tuple[str, ...] = REQUIRED_STUDY_FILES,
) -> list[str]:
    """Compare all calibration artifacts against calibration_studies.json without writing."""
    if not calibration_json_path.exists():
        raise FileNotFoundError(f"Calibration summary JSON not found: {calibration_json_path}")
    missing = [name for name in required_files if not (runs_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing calibration artifact(s) in {runs_dir}: {missing}. "
            "Run `pytest -q -m slow` first to generate them."
        )
    loaded = {
        name: json.loads((runs_dir / name).read_text(encoding="utf-8"))
        for name in required_files
    }
    cal = json.loads(calibration_json_path.read_text(encoding="utf-8"))
    return _validate_loaded_artifacts(loaded, cal, collect_all=True)


def _validate_loaded_artifacts(
    loaded: dict[str, dict[str, Any]],
    cal: dict[str, Any],
    *,
    collect_all: bool = False,
) -> list[str]:
    mismatches: list[str] = []
    sink = mismatches if collect_all else None

    d1 = cal.get("d1_detector_studies", {})
    detectors = d1.get("detectors", [])
    det_by_name = {str(d.get("detector")): d for d in detectors if isinstance(d, dict)}

    if "subgroup_detector" in det_by_name and "d1_subgroup_b1b_clean_fp.json" in loaded:
        entry = det_by_name["subgroup_detector"]
        cf = loaded["d1_subgroup_b1b_clean_fp.json"]["categories"]["clean_fp"]
        _check_count(
            "subgroup_detector.clean_fp",
            cf["count"],
            cf["total"],
            entry["clean_fp_count"],
            entry["clean_fp_total"],
            sink,
        )

    if (
        "noise_detector" in det_by_name
        and "d1_noise_b2_clean_fp.json" in loaded
        and "d1_noise_c3b_asymmetric_power.json" in loaded
    ):
        entry = det_by_name["noise_detector"]
        cf = loaded["d1_noise_b2_clean_fp.json"]["categories"]["clean_fp"]
        _check_count(
            "noise_detector.clean_fp",
            cf["count"],
            cf["total"],
            entry["clean_fp_count"],
            entry["clean_fp_total"],
            sink,
        )
        art_pw = loaded["d1_noise_c3b_asymmetric_power.json"]
        p20 = art_pw["categories"]["asymmetric_p_0_20"]
        p30 = art_pw["categories"]["asymmetric_p_0_30"]
        if f"{p20['count']}/{p20['total']}" not in str(entry.get("targeted_power_label", "")) or int(p30["count"]) != int(p30["total"]):
            msg = (
                f"Count mismatch for noise_detector.targeted_power: artifact has "
                f"p=0.20 -> {p20['count']}/{p20['total']}, p=0.30 -> {p30['count']}/{p30['total']} "
                f"vs label `{entry.get('targeted_power_label')}`."
            )
            if sink is not None:
                sink.append(msg)
            else:
                raise ValueError(msg)

    if "shift_detector" in det_by_name and "d1_shift_c4b_tilt_power_fp.json" in loaded:
        entry = det_by_name["shift_detector"]
        art = loaded["d1_shift_c4b_tilt_power_fp.json"]
        cf = art["categories"]["same_size_clean_fp"]
        td = art["categories"]["tilt_detection"]
        _check_count(
            "shift_detector.clean_fp",
            cf["count"],
            cf["total"],
            entry["clean_fp_count"],
            entry["clean_fp_total"],
            sink,
        )
        if f"{td['count']}/{td['total']}" not in str(entry.get("targeted_power_label", "")):
            msg = (
                f"Count mismatch for shift_detector.tilt_detection: artifact has {td['count']}/{td['total']} "
                f"vs label `{entry.get('targeted_power_label')}`."
            )
            if sink is not None:
                sink.append(msg)
            else:
                raise ValueError(msg)

    d2 = cal.get("d2_verifier_calibration", {})
    if "d2_verifier_calibration.json" in loaded:
        art_d2 = loaded["d2_verifier_calibration.json"]
        for key in ("false_accept", "winners_curse"):
            if key in d2:
                got = art_d2["categories"][key]
                exp = d2[key]
                _check_count(f"d2.{key}", got["count"], got["total"], exp["count"], exp["total"], sink)

    if "d2_power_vs_vault_size.json" in loaded and isinstance(d2.get("power_vs_holdout_size"), list):
        art_pwr = loaded["d2_power_vs_vault_size.json"]
        by_pct = art_pwr["categories"]["power_by_holdout"]
        for p_row in d2["power_vs_holdout_size"]:
            pct = str(p_row["holdout_pct"])
            if pct not in by_pct:
                msg = f"Missing holdout_pct={pct!r} in d2_power_vs_vault_size.json"
                if sink is not None:
                    sink.append(msg)
                    continue
                raise ValueError(msg)
            got = by_pct[pct]
            _check_count(f"d2.power[{pct}].far", got["far_count"], got["far_total"], p_row["far_count"], p_row["far_total"], sink)
            _check_count(
                f"d2.power[{pct}].tar_noise",
                got["tar_noise_count"],
                got["tar_noise_total"],
                p_row["tar_noise_count"],
                p_row["tar_noise_total"],
                sink,
            )
            _check_count(
                f"d2.power[{pct}].tar_subgroup",
                got["tar_subgroup_count"],
                got["tar_subgroup_total"],
                p_row["tar_subgroup_count"],
                p_row["tar_subgroup_total"],
                sink,
            )

    return mismatches


def sync_calibration_artifacts(
    *,
    runs_dir: Path = Path("data/calibration_runs"),
    dest_runs_dir: Path = Path("docs/reports/data/calibration_runs"),
    calibration_json_path: Path = Path("docs/reports/data/calibration_studies.json"),
    required_files: tuple[str, ...] = REQUIRED_STUDY_FILES,
) -> dict[str, str]:
    """Copy calibration artifacts, verify counts against calibration_studies.json, and update sources."""
    if not calibration_json_path.exists():
        raise FileNotFoundError(f"Calibration summary JSON not found: {calibration_json_path}")

    missing = [name for name in required_files if not (runs_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing calibration artifact(s) in {runs_dir}: {missing}. "
            "Run `pytest -q -m slow` first to generate them."
        )

    dest_runs_dir.mkdir(parents=True, exist_ok=True)
    loaded: dict[str, dict[str, Any]] = {}
    sources: dict[str, str] = {}
    for name in required_files:
        src = runs_dir / name
        dst = dest_runs_dir / name
        shutil.copy2(src, dst)
        loaded[name] = json.loads(dst.read_text(encoding="utf-8"))
        sources[name] = _source_tag(dst, _sha256_file(dst))

    cal = json.loads(calibration_json_path.read_text(encoding="utf-8"))

    # Verify and rewrite D1 entries
    d1 = cal.get("d1_detector_studies", {})
    detectors = d1.get("detectors", [])
    det_by_name = {str(d.get("detector")): d for d in detectors if isinstance(d, dict)}

    if "subgroup_detector" in det_by_name and "d1_subgroup_b1b_clean_fp.json" in loaded:
        entry = det_by_name["subgroup_detector"]
        art = loaded["d1_subgroup_b1b_clean_fp.json"]
        cf = art["categories"]["clean_fp"]
        _check_count("subgroup_detector.clean_fp", cf["count"], cf["total"], entry["clean_fp_count"], entry["clean_fp_total"])
        b5b_src = d1.get("b5b_detector_grid", {}).get("source")
        entry["source"] = (
            f"{sources['d1_subgroup_b1b_clean_fp.json']} + {b5b_src}"
            if b5b_src
            else sources["d1_subgroup_b1b_clean_fp.json"]
        )

    if (
        "noise_detector" in det_by_name
        and "d1_noise_b2_clean_fp.json" in loaded
        and "d1_noise_c3b_asymmetric_power.json" in loaded
    ):
        entry = det_by_name["noise_detector"]
        art_fp = loaded["d1_noise_b2_clean_fp.json"]
        cf = art_fp["categories"]["clean_fp"]
        _check_count("noise_detector.clean_fp", cf["count"], cf["total"], entry["clean_fp_count"], entry["clean_fp_total"])
        art_pw = loaded["d1_noise_c3b_asymmetric_power.json"]
        p20 = art_pw["categories"]["asymmetric_p_0_20"]
        p30 = art_pw["categories"]["asymmetric_p_0_30"]
        if f"{p20['count']}/{p20['total']}" not in str(entry.get("targeted_power_label", "")) or int(p30["count"]) != int(p30["total"]):
            raise ValueError(
                f"Count mismatch for noise_detector.targeted_power: artifact has "
                f"p=0.20 -> {p20['count']}/{p20['total']}, p=0.30 -> {p30['count']}/{p30['total']} "
                f"vs label `{entry.get('targeted_power_label')}`."
            )
        b5b_src = d1.get("b5b_detector_grid", {}).get("source")
        combined = f"{sources['d1_noise_b2_clean_fp.json']} + {sources['d1_noise_c3b_asymmetric_power.json']}"
        entry["source"] = f"{combined} + {b5b_src}" if b5b_src else combined

    if "shift_detector" in det_by_name and "d1_shift_c4b_tilt_power_fp.json" in loaded:
        entry = det_by_name["shift_detector"]
        art = loaded["d1_shift_c4b_tilt_power_fp.json"]
        cf = art["categories"]["same_size_clean_fp"]
        td = art["categories"]["tilt_detection"]
        _check_count("shift_detector.clean_fp", cf["count"], cf["total"], entry["clean_fp_count"], entry["clean_fp_total"])
        if f"{td['count']}/{td['total']}" not in str(entry.get("targeted_power_label", "")):
            raise ValueError(
                f"Count mismatch for shift_detector.tilt_detection: artifact has {td['count']}/{td['total']} "
                f"vs label `{entry.get('targeted_power_label')}`."
            )
        entry["source"] = sources["d1_shift_c4b_tilt_power_fp.json"]

    # Update top-level D1 source only when all 3 detectors were updated without leftover transcribed entries
    if detectors and all("transcribed from " not in str(d.get("source", "")) for d in detectors if isinstance(d, dict)):
        d1["source"] = "; ".join(
            sources[k]
            for k in (
                "d1_subgroup_b1b_clean_fp.json",
                "d1_noise_b2_clean_fp.json",
                "d1_noise_c3b_asymmetric_power.json",
                "d1_shift_c4b_tilt_power_fp.json",
            )
            if k in sources
        )

    # Verify and rewrite D2 Verifier calibration & power entries
    d2 = cal.get("d2_verifier_calibration", {})
    if "d2_verifier_calibration.json" in loaded:
        art_d2 = loaded["d2_verifier_calibration.json"]
        for key in ("false_accept", "winners_curse"):
            if key in d2:
                got = art_d2["categories"][key]
                exp = d2[key]
                _check_count(f"d2.{key}", got["count"], got["total"], exp["count"], exp["total"])
                exp["source"] = sources["d2_verifier_calibration.json"]

    if "d2_power_vs_vault_size.json" in loaded and isinstance(d2.get("power_vs_holdout_size"), list):
        art_pwr = loaded["d2_power_vs_vault_size.json"]
        by_pct = art_pwr["categories"]["power_by_holdout"]
        for p_row in d2["power_vs_holdout_size"]:
            pct = str(p_row["holdout_pct"])
            if pct not in by_pct:
                raise ValueError(f"Missing holdout_pct={pct!r} in d2_power_vs_vault_size.json")
            got = by_pct[pct]
            _check_count(f"d2.power[{pct}].far", got["far_count"], got["far_total"], p_row["far_count"], p_row["far_total"])
            _check_count(
                f"d2.power[{pct}].tar_noise",
                got["tar_noise_count"],
                got["tar_noise_total"],
                p_row["tar_noise_count"],
                p_row["tar_noise_total"],
            )
            _check_count(
                f"d2.power[{pct}].tar_subgroup",
                got["tar_subgroup_count"],
                got["tar_subgroup_total"],
                p_row["tar_subgroup_count"],
                p_row["tar_subgroup_total"],
            )
            p_row["source"] = sources["d2_power_vs_vault_size.json"]

    if (
        "d2_verifier_calibration.json" in sources
        and "d2_power_vs_vault_size.json" in sources
    ):
        d2["source"] = f"{sources['d2_verifier_calibration.json']} + {sources['d2_power_vs_vault_size.json']}"

    calibration_json_path.write_text(json.dumps(cal, indent=2) + "\n", encoding="utf-8")
    return sources


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sync calibration artifacts from data/calibration_runs/ to docs/reports/data/calibration_runs/."
    )
    parser.add_argument("--runs-dir", type=Path, default=Path("data/calibration_runs"))
    parser.add_argument("--dest-runs-dir", type=Path, default=Path("docs/reports/data/calibration_runs"))
    parser.add_argument(
        "--calibration-json",
        type=Path,
        default=Path("docs/reports/data/calibration_studies.json"),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check all artifacts against calibration_studies.json and print all mismatches without copying or writing.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.dry_run:
        mismatches = collect_calibration_mismatches(
            runs_dir=args.runs_dir,
            calibration_json_path=args.calibration_json,
        )
        if mismatches:
            for msg in mismatches:
                print(f"MISMATCH: {msg}")
            return 1
        print("OK: all calibration artifacts match calibration_studies.json")
        return 0
    sources = sync_calibration_artifacts(
        runs_dir=args.runs_dir,
        dest_runs_dir=args.dest_runs_dir,
        calibration_json_path=args.calibration_json,
    )
    for name, src in sorted(sources.items()):
        print(f"Synced {name} -> {src}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
