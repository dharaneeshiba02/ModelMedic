"""Read-only diagnostic: why did the benchmark accept only 25/99 scenarios?

Usage (from the project root, venv active):
    .venv\\Scripts\\python.exe scripts\\why_25_of_99.py
    .venv\\Scripts\\python.exe scripts\\why_25_of_99.py --policy fixed_playbook --file data\\benchmarks\\benchmark_runs_medium.parquet

It only reads the benchmark parquet. It changes nothing and never touches the vault.
"""

from __future__ import annotations

import argparse

import polars as pl


def pick(cols: list[str], options: list[str]) -> str | None:
    lower = {c.lower(): c for c in cols}
    for o in options:
        if o in lower:
            return lower[o]
    return None


def classify(status: str, reason: str) -> str:
    r = (reason or "").lower()
    if status == "ACCEPTED_AWAITING_APPROVAL":
        return "ACCEPTED"
    if status == "NO_FAILURE_DETECTED":
        return "no failure detected (nothing to repair)"
    if status == "CRITIC_VETO":
        return "critic veto on validation (vault not read)"
    if status == "NO_SAFE_REPAIR_ORIGINAL_KEPT":
        if "no candidate beat original" in r:
            return "A: no attempt improved on VALIDATION (vault never read)"
        if "insufficient vault evidence" in r:
            return "B1: target group too small in vault"
        has_margin = "below required margin" in r
        has_ci = "does not exclude zero" in r
        has_harm = "harm elsewhere" in r
        if has_harm and (has_margin or has_ci):
            return "B4: vault gain too small AND harm over tolerance"
        if has_harm:
            return "B3: harm elsewhere over tolerance"
        if has_margin and has_ci:
            return "B2: vault gain below margin and CI includes 0"
        if has_ci:
            return "B2b: gain ok but CI includes 0 (too little evidence)"
        if has_margin:
            return "B2c: gain below the 0.01 margin"
        return "other (see printed reasons)"
    return f"other status: {status}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="data/benchmarks/benchmark_runs_medium.parquet")
    ap.add_argument("--policy", default="fixed_playbook")
    args = ap.parse_args()

    pl.Config.set_tbl_rows(60)
    pl.Config.set_fmt_str_lengths(80)
    pl.Config.set_tbl_width_chars(220)
    df = pl.read_parquet(args.file)
    cols = df.columns
    print("columns:", cols, "\n")

    c_pol = pick(cols, ["policy", "policy_name", "arm"])
    c_stat = pick(cols, ["final_status", "status", "pipeline_status", "outcome"])
    c_fam = pick(cols, ["failure_family", "failure_type", "family"])
    c_mod = pick(cols, ["model_family", "model", "model_name"])
    c_ds = pick(cols, ["dataset", "dataset_name"])
    c_reason = pick(cols, ["stop_reason", "verifier_reason", "reason"])
    c_gain = pick(cols, ["verifier_gain"])
    if not (c_pol and c_stat and c_reason):
        print("Could not find policy/status/reason columns; send me the column list above.")
        return

    d = df.filter(pl.col(c_pol) == args.policy)
    print(f"policy={args.policy}  rows={d.height}\n")
    d = d.with_columns(
        pl.struct([c_stat, c_reason])
        .map_elements(lambda s: classify(str(s[c_stat]), str(s[c_reason])), return_dtype=pl.Utf8)
        .alias("cause")
    )

    print("== 1. Where the 99 scenarios go ==")
    print(d.group_by("cause").len().sort("len", descending=True))

    for label, col in (("failure family", c_fam), ("model", c_mod), ("dataset", c_ds)):
        if col:
            print(f"\n== 2. Causes by {label} ==")
            print(d.group_by([col, "cause"]).len().sort([col, "len"], descending=[False, True]))

    if c_gain:
        print("\n== 3. Vault gain of scenarios that reached the Verifier (mean / min / max) ==")
        reached = d.filter(pl.col("cause").str.starts_with("B") | (pl.col("cause") == "ACCEPTED"))
        print(
            reached.group_by("cause")
            .agg(
                pl.len().alias("n"),
                pl.col(c_gain).mean().round(4).alias("mean_gain"),
                pl.col(c_gain).min().round(4).alias("min_gain"),
                pl.col(c_gain).max().round(4).alias("max_gain"),
            )
            .sort("n", descending=True)
        )

    other = d.filter(pl.col("cause").str.starts_with("other"))
    if other.height:
        print("\n== 4. Reasons not recognised (first 80 chars each) ==")
        print(other.select(pl.col(c_reason).str.slice(0, 80).alias("reason")).group_by("reason").len())


if __name__ == "__main__":
    main()
