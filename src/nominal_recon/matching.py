"""Document level matching engine.

The engine runs a ladder of matching stages, strictest first.  Each stage
only sees entries that earlier stages left unmatched, so a line is explained
by the tightest rule that fits it and nothing is matched twice.

Three cardinalities are supported:

``one_to_one``    pair a single GL line with a single source line.
``one_to_many``   one line on one side against several on the other.
``many_to_many``  a whole reference bucket that nets off across both sides.

Amounts are compared in integer minor units, never as floats.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from .config import MatchStage, ReconConfig

#: Above this many candidate pairs inside one key bucket the engine stops
#: building the full cross product and falls back to an ordered walk.
MAX_PAIRS_PER_BUCKET = 50_000

SEPARATOR = "\x1f"
JOIN = "|"


@dataclass
class MatchOutcome:
    """Everything the matcher produced for one run."""

    documents: pd.DataFrame
    matches: pd.DataFrame
    stage_stats: pd.DataFrame

    @property
    def matched_entry_count(self) -> int:
        if self.documents.empty:
            return 0
        return int((self.documents["match_status"] == "MATCHED").sum())

    @property
    def unmatched_entry_count(self) -> int:
        if self.documents.empty:
            return 0
        return int((self.documents["match_status"] == "UNMATCHED").sum())

    @property
    def match_rate(self) -> float:
        total = len(self.documents)
        return float(self.matched_entry_count / total) if total else 0.0


# --------------------------------------------------------------------------
# Key handling
# --------------------------------------------------------------------------


def _stage_keys(stage: MatchStage) -> list[str]:
    keys = list(stage.keys)
    if stage.require_same_period and "period" not in keys:
        keys.append("period")
    return keys


def _key_series(frame: pd.DataFrame, keys: Sequence[str]) -> pd.Series:
    """Build a single comparable key from the stage's key columns.

    Rows with a null in any key component get a null key and are skipped by
    the stage: a blank reference must never match another blank reference.
    """
    parts: list[pd.Series] = []
    valid = pd.Series(True, index=frame.index)
    for key in keys:
        if key == "abs_amount_minor":
            series = frame["amount_minor"].abs()
        elif key == "posting_date":
            series = pd.to_datetime(frame["posting_date"], errors="coerce").dt.strftime(
                "%Y-%m-%d"
            )
        else:
            series = frame[key]
        valid &= series.notna()
        parts.append(series.astype(object).map(lambda v: "" if v is None else str(v)))
    if not parts:
        return pd.Series([None] * len(frame), index=frame.index, dtype=object)
    combined = parts[0].str.cat(parts[1:], sep=SEPARATOR) if len(parts) > 1 else parts[0]
    return combined.where(valid, None)


#: Stand-in for "any amount", small enough that differences never overflow.
UNBOUNDED_MINOR = 1 << 50


def _tolerance_minor(stage: MatchStage, cfg: ReconConfig, magnitude_minor: np.ndarray) -> np.ndarray:
    """Per-candidate amount tolerance, in minor units."""
    if stage.allow_any_amount:
        return np.full(magnitude_minor.shape, UNBOUNDED_MINOR, dtype="int64")
    if stage.amount_tolerance is not None:
        base = float(stage.amount_tolerance)
        pct = 0.0
    else:
        base = float(cfg.tolerances.amount_abs)
        pct = float(cfg.tolerances.amount_pct)
    absolute = np.full(magnitude_minor.shape, round(base * 100), dtype="int64")
    if pct:
        proportional = np.rint(np.abs(magnitude_minor) * pct).astype("int64")
        return np.maximum(absolute, proportional)
    return absolute


def _date_window(stage: MatchStage, cfg: ReconConfig) -> int | None:
    if stage.date_window_days is not None:
        return int(stage.date_window_days)
    return None


# --------------------------------------------------------------------------
# Pairing
# --------------------------------------------------------------------------


def _pair_bucket(
    gl: pd.DataFrame,
    src: pd.DataFrame,
    stage: MatchStage,
    cfg: ReconConfig,
) -> list[tuple[int, int, int, int]]:
    """Greedily pair GL and source rows inside one key bucket.

    Returns ``(gl_index, src_index, amount_diff_minor, date_diff_days)``.
    Candidates are preferred by the smallest amount difference, then the
    smallest date gap, so the cleanest pairs are taken first.
    """
    n, m = len(gl), len(src)
    if n == 0 or m == 0:
        return []

    gl_amt = gl["amount_minor"].to_numpy(dtype="int64")
    src_amt = src["amount_minor"].to_numpy(dtype="int64")
    gl_date = pd.to_datetime(gl["posting_date"]).to_numpy(dtype="datetime64[D]")
    src_date = pd.to_datetime(src["posting_date"]).to_numpy(dtype="datetime64[D]")
    gl_idx = gl.index.to_numpy()
    src_idx = src.index.to_numpy()
    window = _date_window(stage, cfg)

    if n * m > MAX_PAIRS_PER_BUCKET:
        return _pair_bucket_ordered(
            gl_idx, src_idx, gl_amt, src_amt, gl_date, src_date, stage, cfg, window
        )

    amount_diff = gl_amt[:, None] - src_amt[None, :]
    tolerance = _tolerance_minor(stage, cfg, gl_amt[:, None] * np.ones((1, m), dtype="int64"))
    ok = np.abs(amount_diff) <= tolerance

    date_diff = (gl_date[:, None] - src_date[None, :]).astype("timedelta64[D]").astype("int64")
    if window is not None:
        ok &= np.abs(date_diff) <= window

    rows, cols = np.nonzero(ok)
    if rows.size == 0:
        return []

    order = np.lexsort((np.abs(date_diff[rows, cols]), np.abs(amount_diff[rows, cols])))
    taken_gl: set[int] = set()
    taken_src: set[int] = set()
    pairs: list[tuple[int, int, int, int]] = []
    for pos in order:
        i, j = int(rows[pos]), int(cols[pos])
        if i in taken_gl or j in taken_src:
            continue
        taken_gl.add(i)
        taken_src.add(j)
        pairs.append(
            (
                int(gl_idx[i]),
                int(src_idx[j]),
                int(amount_diff[i, j]),
                int(date_diff[i, j]),
            )
        )
        if len(taken_gl) == n or len(taken_src) == m:
            break
    return pairs


def _pair_bucket_ordered(
    gl_idx: np.ndarray,
    src_idx: np.ndarray,
    gl_amt: np.ndarray,
    src_amt: np.ndarray,
    gl_date: np.ndarray,
    src_date: np.ndarray,
    stage: MatchStage,
    cfg: ReconConfig,
    window: int | None,
) -> list[tuple[int, int, int, int]]:
    """Linear fallback for very large buckets: sort both sides and walk them."""
    gl_order = np.lexsort((gl_date, gl_amt))
    src_order = np.lexsort((src_date, src_amt))
    pairs: list[tuple[int, int, int, int]] = []
    i = j = 0
    while i < len(gl_order) and j < len(src_order):
        gi, sj = gl_order[i], src_order[j]
        diff = int(gl_amt[gi] - src_amt[sj])
        tol = int(_tolerance_minor(stage, cfg, np.array([gl_amt[gi]], dtype="int64"))[0])
        if abs(diff) > tol:
            if diff < 0:
                i += 1
            else:
                j += 1
            continue
        date_diff = int((gl_date[gi] - src_date[sj]).astype("timedelta64[D]").astype("int64"))
        if window is not None and abs(date_diff) > window:
            # Same amount, wrong date: step the earlier side on.
            if date_diff < 0:
                i += 1
            else:
                j += 1
            continue
        pairs.append((int(gl_idx[gi]), int(src_idx[sj]), diff, date_diff))
        i += 1
        j += 1
    return pairs


def _group_tolerance_ok(
    gl_sum: int, src_sum: int, stage: MatchStage, cfg: ReconConfig
) -> tuple[bool, int]:
    diff = int(gl_sum - src_sum)
    tol = int(_tolerance_minor(stage, cfg, np.array([gl_sum], dtype="int64"))[0])
    return abs(diff) <= tol, diff


# --------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------


def match_documents(
    entries: pd.DataFrame,
    cfg: ReconConfig,
    *,
    run_id: str,
) -> MatchOutcome:
    """Run the configured matching ladder over canonical entries."""
    required = {"entry_id", "side", "subnominal", "period", "amount_minor", "posting_date"}
    missing = required - set(entries.columns)
    if missing:
        raise ValueError(f"match_documents: entries missing column(s) {sorted(missing)}")

    work = entries.reset_index(drop=True).copy()
    work["posting_date"] = pd.to_datetime(work["posting_date"], errors="coerce")
    if "amount_base" not in work.columns:
        work["amount_base"] = work["amount_minor"] / 100.0

    assigned = pd.Series(False, index=work.index)
    assignment: dict[int, dict] = {}
    match_rows: list[dict] = []
    stage_stats: list[dict] = []
    counter = itertools.count(1)

    def next_match_id() -> str:
        return f"M{next(counter):07d}"

    for stage in cfg.matching.active_stages:
        keys = _stage_keys(stage)
        pool = work.loc[~assigned]
        stage_matches = 0
        stage_entries = 0
        stage_amount = 0.0

        if not pool.empty:
            pool_keys = _key_series(pool, keys)
            usable = pool.loc[pool_keys.notna()].copy()
            usable["_key"] = pool_keys.loc[pool_keys.notna()]

            if not usable.empty:
                gl_all = usable[usable["side"] == "gl"]
                src_all = usable[usable["side"] == "source"]
                shared = set(gl_all["_key"]) & set(src_all["_key"])

                if shared:
                    gl_groups = {k: g for k, g in gl_all.groupby("_key", sort=False) if k in shared}
                    src_groups = {
                        k: g for k, g in src_all.groupby("_key", sort=False) if k in shared
                    }

                    for key in sorted(shared):
                        gl_bucket = gl_groups[key]
                        src_bucket = src_groups[key]

                        if stage.cardinality == "one_to_one":
                            produced = _emit_pairs(
                                _pair_bucket(gl_bucket, src_bucket, stage, cfg),
                                work=work,
                                stage=stage,
                                key=key,
                                keys=keys,
                                cfg=cfg,
                                run_id=run_id,
                                assignment=assignment,
                                assigned=assigned,
                                match_rows=match_rows,
                                next_match_id=next_match_id,
                            )
                        else:
                            produced = _emit_group(
                                gl_bucket,
                                src_bucket,
                                work=work,
                                stage=stage,
                                key=key,
                                keys=keys,
                                cfg=cfg,
                                run_id=run_id,
                                assignment=assignment,
                                assigned=assigned,
                                match_rows=match_rows,
                                next_match_id=next_match_id,
                            )
                        stage_matches += produced[0]
                        stage_entries += produced[1]
                        stage_amount += produced[2]

        stage_stats.append(
            {
                "run_id": run_id,
                "match_stage": stage.name,
                "cardinality": stage.cardinality,
                "keys": "+".join(keys),
                "matches": stage_matches,
                "entries_matched": stage_entries,
                "gl_amount_matched": round(stage_amount, 2),
                "entries_remaining": int((~assigned).sum()),
                "description": stage.description,
            }
        )

    documents = _build_documents(work, assignment, run_id=run_id)
    matches = pd.DataFrame(match_rows)
    return MatchOutcome(
        documents=documents,
        matches=matches,
        stage_stats=pd.DataFrame(stage_stats),
    )


def _emit_pairs(
    pairs: Iterable[tuple[int, int, int, int]],
    *,
    work: pd.DataFrame,
    stage: MatchStage,
    key: str,
    keys: Sequence[str],
    cfg: ReconConfig,
    run_id: str,
    assignment: dict[int, dict],
    assigned: pd.Series,
    match_rows: list[dict],
    next_match_id,
) -> tuple[int, int, float]:
    """Record one-to-one matches and mark both entries as assigned."""
    count = entries_matched = 0
    amount = 0.0
    for gl_index, src_index, diff_minor, date_diff in pairs:
        match_id = next_match_id()
        gl_row = work.loc[gl_index]
        src_row = work.loc[src_index]
        amount_diff = diff_minor / 100.0
        period_diff = bool(gl_row["period"] != src_row["period"])

        for index, counter_row in ((gl_index, src_row), (src_index, gl_row)):
            assignment[index] = {
                "match_id": match_id,
                "match_stage": stage.name,
                "match_cardinality": stage.cardinality,
                "match_key": _readable_key(key, keys),
                "counter_entry_ids": str(counter_row["entry_id"]),
                "counter_amount_base": float(counter_row["amount_base"]),
                "amount_diff": amount_diff,
                "date_diff_days": int(date_diff),
                "period_diff": period_diff,
            }
            assigned.loc[index] = True

        match_rows.append(
            {
                "run_id": run_id,
                "match_id": match_id,
                "match_stage": stage.name,
                "match_cardinality": stage.cardinality,
                "match_key": _readable_key(key, keys),
                "nominal": gl_row.get("nominal"),
                "subnominal": gl_row["subnominal"],
                "period": gl_row["period"],
                "gl_entry_count": 1,
                "source_entry_count": 1,
                "gl_amount_base": float(gl_row["amount_base"]),
                "source_amount_base": float(src_row["amount_base"]),
                "amount_diff": amount_diff,
                "within_tolerance": abs(amount_diff)
                <= cfg.tolerances.document_tolerance(float(gl_row["amount_base"])),
                "max_date_diff_days": int(abs(date_diff)),
                "gl_entry_ids": str(gl_row["entry_id"]),
                "source_entry_ids": str(src_row["entry_id"]),
            }
        )
        count += 1
        entries_matched += 2
        amount += float(gl_row["amount_base"])
    return count, entries_matched, amount


def _emit_group(
    gl_bucket: pd.DataFrame,
    src_bucket: pd.DataFrame,
    *,
    work: pd.DataFrame,
    stage: MatchStage,
    key: str,
    keys: Sequence[str],
    cfg: ReconConfig,
    run_id: str,
    assignment: dict[int, dict],
    assigned: pd.Series,
    match_rows: list[dict],
    next_match_id,
) -> tuple[int, int, float]:
    """Record a set match where a whole bucket nets off across both sides."""
    if stage.cardinality == "one_to_many" and min(len(gl_bucket), len(src_bucket)) != 1:
        return 0, 0, 0.0

    gl_sum = int(gl_bucket["amount_minor"].sum())
    src_sum = int(src_bucket["amount_minor"].sum())
    ok, diff_minor = _group_tolerance_ok(gl_sum, src_sum, stage, cfg)
    if not ok:
        return 0, 0, 0.0

    window = _date_window(stage, cfg)
    dates = pd.concat([gl_bucket["posting_date"], src_bucket["posting_date"]])
    span = int((dates.max() - dates.min()).days) if len(dates) else 0
    if window is not None and span > window:
        return 0, 0, 0.0

    match_id = next_match_id()
    gl_ids = JOIN.join(gl_bucket["entry_id"].astype(str))
    src_ids = JOIN.join(src_bucket["entry_id"].astype(str))
    amount_diff = diff_minor / 100.0
    periods = set(gl_bucket["period"]) | set(src_bucket["period"])
    period_diff = len(periods) > 1
    readable = _readable_key(key, keys)

    for bucket, counter_ids, counter_sum in (
        (gl_bucket, src_ids, src_sum),
        (src_bucket, gl_ids, gl_sum),
    ):
        for index in bucket.index:
            assignment[index] = {
                "match_id": match_id,
                "match_stage": stage.name,
                "match_cardinality": stage.cardinality,
                "match_key": readable,
                "counter_entry_ids": counter_ids,
                "counter_amount_base": counter_sum / 100.0,
                "amount_diff": amount_diff,
                "date_diff_days": span,
                "period_diff": period_diff,
            }
            assigned.loc[index] = True

    match_rows.append(
        {
            "run_id": run_id,
            "match_id": match_id,
            "match_stage": stage.name,
            "match_cardinality": stage.cardinality,
            "match_key": readable,
            "nominal": gl_bucket.iloc[0].get("nominal"),
            "subnominal": gl_bucket.iloc[0]["subnominal"],
            "period": sorted(periods)[0],
            "gl_entry_count": len(gl_bucket),
            "source_entry_count": len(src_bucket),
            "gl_amount_base": gl_sum / 100.0,
            "source_amount_base": src_sum / 100.0,
            "amount_diff": amount_diff,
            "within_tolerance": abs(amount_diff)
            <= cfg.tolerances.document_tolerance(gl_sum / 100.0),
            "max_date_diff_days": span,
            "gl_entry_ids": gl_ids,
            "source_entry_ids": src_ids,
        }
    )
    return 1, len(gl_bucket) + len(src_bucket), float(gl_sum / 100.0)


def _readable_key(key: str, keys: Sequence[str]) -> str:
    values = key.split(SEPARATOR)
    return ", ".join(f"{name}={value}" for name, value in zip(keys, values))


def _build_documents(
    work: pd.DataFrame, assignment: dict[int, dict], *, run_id: str
) -> pd.DataFrame:
    """One row per entry with its match outcome."""
    columns = [
        "entry_id",
        "side",
        "nominal",
        "subnominal",
        "period",
        "document_number",
        "document_line",
        "posting_date",
        "match_ref",
        "amount_base",
        "amount_minor",
    ]
    present = [c for c in columns if c in work.columns]
    documents = work[present].copy()
    documents.insert(0, "run_id", run_id)

    detail = pd.DataFrame.from_dict(assignment, orient="index")
    for column in (
        "match_id",
        "match_stage",
        "match_cardinality",
        "match_key",
        "counter_entry_ids",
        "counter_amount_base",
        "amount_diff",
        "date_diff_days",
        "period_diff",
    ):
        documents[column] = detail[column] if column in detail.columns else None

    documents["match_status"] = np.where(
        documents["match_id"].notna(), "MATCHED", "UNMATCHED"
    )
    documents["break_type"] = None
    return documents.reset_index(drop=True)


def unmatched(documents: pd.DataFrame, side: str | None = None) -> pd.DataFrame:
    """The still-unexplained entries, optionally for one side."""
    out = documents[documents["match_status"] == "UNMATCHED"]
    if side:
        out = out[out["side"] == side]
    return out.reset_index(drop=True)


def residual_matches(documents: pd.DataFrame, *, min_abs: float = 0.0) -> pd.DataFrame:
    """Matched entries that still carry an amount difference."""
    matched = documents[documents["match_status"] == "MATCHED"]
    residual = matched[matched["amount_diff"].abs() > min_abs]
    return residual.reset_index(drop=True)
