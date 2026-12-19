# Nominal 17029 reconciliation

A Python reconciliation engine for general ledger nominal **17029**. It
reconciles the ledger against its source/sub-ledger feed at two levels —
**subnominal** (balance) and **document** (line item) — and keeps every
backend dataset as **Parquet**.

The design goal is a reconciliation that is *provable*, not merely indicative:
for every subnominal and period, the signed reconciling items add back to the
balance difference exactly. If they ever do not, the run says so and exits
non-zero.

---

## Quick start

```bash
pip install -e ".[dev]"

recon17029 validate                 # check the configuration
recon17029 sample                   # write demo extracts into inbox/
recon17029 ingest                   # CSV/Excel -> canonical Parquet
recon17029 run --report             # reconcile, print, export
```

`recon17029 run` prints the reconciliation statement, the subnominal position
and the exception list. Everything it computed is also written to Parquet
under `data/`, keyed by run id.

From Python:

```python
from nominal_recon import ParquetStore, ingest_all, load_config, run_reconciliation

cfg = load_config("config/nominal_17029.yaml")
store = ParquetStore.from_config(cfg.storage)

ingest_all(store, cfg)
result = run_reconciliation(store, cfg, period_from="2026-01", period_to="2026-03")

print(result.summary())
print(result.subnominal_view())
result.breaks.query("severity == 'HIGH'")
```

---

## The two levels

### Subnominal level

For every `(subnominal, period)` the engine compares the two balances, applies
the tolerance for that subnominal and classifies the position as `BALANCED`,
`WITHIN_TOLERANCE` or `BREAK`. It then decomposes the difference:

```
difference = matched_residual + unmatched_gl - unmatched_source
```

and separately checks that the signed document breaks add back to the same
number. What is left over is `proof_difference`, and `proof_ok` is true only
when it is zero. A non-zero value means the document view and the balance view
disagree — a data or engine integrity problem, not an accounting one — so the
CLI exits with code `3`.

### Document level

Entries are matched line by line through a configurable ladder of stages,
strictest first. Each stage only sees what earlier stages left unmatched, so
an item is explained by the tightest rule that fits it and nothing is ever
matched twice.

The shipped ladder:

| # | Stage | Keys | Cardinality |
|---|-------|------|-------------|
| 1 | `exact_ref_amount` | subnominal + reference + amount | 1:1 |
| 2 | `ref_amount_tolerance` | subnominal + reference | 1:1 |
| 3 | `document_amount` | subnominal + document no. + amount | 1:1 |
| 4 | `ref_group_net` | subnominal + reference | m:m |
| 5 | `counterparty_amount_window` | subnominal + counterparty + amount | 1:1 |
| 6 | `amount_date_window` | subnominal + amount | 1:1 |
| 7 | `ref_amount_difference` | subnominal + reference | 1:1 |

Stage 4 handles the case where one ledger line faces several feed lines that
net to it. Stage 7 deliberately pairs the two sides on reference whatever the
amounts say, so a genuine disagreement is reported **once** as an amount
difference rather than twice as a pair of one-sided items. It is last so it
never pre-empts a tighter rule, and it never suppresses a break.

Within a key bucket, candidates are preferred by smallest amount difference
then smallest date gap, and taken greedily. Buckets whose cross product would
exceed `MAX_PAIRS_PER_BUCKET` fall back to an ordered walk over both sides.

---

## Break types

| Type | Meaning |
|------|---------|
| `MISSING_IN_SOURCE` | On the ledger, nothing on the source side. |
| `MISSING_IN_GL` | In the feed, never posted to the ledger. |
| `AMOUNT_DIFFERENCE` | Matched, but the two sides disagree on the amount. |
| `TIMING_DIFFERENCE` | Matched, but the legs fall in different periods. |
| `SUBNOMINAL_MISMATCH` | On both sides under *different* subnominals. |
| `DUPLICATE` | The same item twice on one side. |
| `UNEXPLAINED` | A subnominal residual no document break accounts for. |

Three further types are advisory controls raised at subnominal level with a
`break_amount` of zero, so they appear in the exception list without
disturbing the proof: `POSTING_TO_INACTIVE`, `EXPECTED_ZERO_BALANCE` and
`UNKNOWN_SUBNOMINAL`.

Every break carries ageing (`age_days`, `age_bucket`), a `severity` derived
from value and age, the owning team from the subnominal reference data, and a
plain-English `explanation`.

---

## Money

Float money cannot be compared with `==`. Amounts are converted to integer
minor units (`amount_minor`) on ingest, rounded half away from zero as
accountants expect, and **all matching is done on those integers**. Floats are
only used for presentation and for tolerance arithmetic.

Tolerances come in three flavours:

- `amount_abs` — absolute, per document match
- `amount_pct` — proportional, for large values; the wider of the two wins
- `subnominal_abs` — per subnominal balance, overridable per subnominal

---

## Parquet backend

Everything the engine persists is Parquet. No database, no CSV, no pickle:
CSV and Excel appear only as inbound extracts and as outbound human reports.

```
data/
  entries/            period=/side=/part-*.parquet
  recon_documents/    run_id=/part-*.parquet
  recon_matches/      run_id=/part-*.parquet
  recon_subnominal/   run_id=/part-*.parquet
  recon_breaks/       run_id=/part-*.parquet
  runs/               part-*.parquet
```

| Table | Grain |
|-------|-------|
| `entries` | One canonical ledger line. |
| `recon_documents` | One row per line per run, with its match outcome. |
| `recon_matches` | One row per matched set. |
| `recon_subnominal` | One row per subnominal per period per run. |
| `recon_breaks` | One row per reconciling item. |
| `runs` | Run registry: scope, totals, timings, config fingerprint. |

Every table has an explicit Arrow schema in `schema.py`, enforced on write:
required columns may not be missing or null, unknown columns are dropped, and
types are coerced from whatever the extract supplied. `recon17029 schema`
prints the full data dictionary.

Writes are staged into `data/.staging` and promoted with an atomic rename, so
a crashed run cannot leave a half-written partition behind. Re-running a run id
replaces its partition rather than appending to it, and `storage.retain_runs`
prunes history automatically.

### Why partition that way

`entries` is partitioned by `period / side` because period range and side are
the filters every run applies — `read_entries` pushes them down to the dataset
so a monthly run never reads a year of data. The run outputs are partitioned by
`run_id` so one run can be rewritten, read back or deleted on its own.

Partition keys are deliberately string-typed. An integer key comes back from a
bare `pandas.read_parquet` as a dictionary array that pandas cannot convert,
and these files are meant to open in anything — pandas, Polars, DuckDB, Spark:

```python
import pandas as pd
pd.read_parquet("data/entries")          # whole canonical store
pd.read_parquet("data/recon_breaks")     # every break, every run
```

```sql
-- DuckDB, no Python at all
SELECT subnominal, period, sum(break_amount)
FROM 'data/recon_breaks/**/*.parquet'
GROUP BY 1, 2;
```

---

## Configuration

Everything is driven from `config/nominal_17029.yaml` — feeds, column
mappings, subnominal reference data, tolerances and the matching ladder. A new
feed or a changed tolerance never needs a code change.

To point the engine at real extracts, change `sources[].path` and
`sources[].column_map`. The left-hand side of `column_map` is a canonical
column from `schema.ENTRIES`; the right-hand side is the column name in the
file.

```yaml
sources:
  - name: "gl_17029"
    side: "gl"                       # the ledger
    format: "csv"                    # csv | tsv | excel | parquet
    path: "inbox/gl/*.csv"
    column_map:
      subnominal: "SubAccount"
      document_number: "DocNo"
      posting_date: "PostingDate"
      reference: "Reference"
    amount_from_debit_credit:        # or map `amount` directly
      debit: "DebitAmount"
      credit: "CreditAmount"
    filters:
      nominal_in: ["17029"]
      exclude_zero_amounts: true
```

Useful source options:

- `sign: invert` — when the feed is held as the contra of the ledger
- `reference_fallbacks` — canonical columns to fall back on for the match
  reference when the primary one is blank
- `subnominal_from` / `subnominal_regex` — derive the subnominal from another
  column when the feed does not carry it
- `filters` — `nominal_in`, `subnominal_in`, `subnominal_not_in`, `equals`,
  `period_from`, `period_to`, `exclude_zero_amounts`, `exclude_reversals`

Matching references are normalised before comparison: punctuation and
whitespace removed, upper-cased, and zero padding stripped from in front of the
numeric part — so the ledger's `PAY-000123` and the feed's `pay 123` meet as
`PAY123`. References shorter than `reference_min_length` are blanked, so stubs
like `0` or `-` never match each other.

Several feeds may share a side. Reloading one feed replaces only its own rows
in the periods it covers (`--mode replace_source`), leaving the other feed on
that side untouched.

### Fiscal calendar

Periods default to calendar months derived from `posting_date`. If the entity
is on a non-calendar fiscal calendar, map `period` (and optionally
`fiscal_year`) from the feed and the engine will use those verbatim.

---

## CLI

| Command | What it does |
|---------|--------------|
| `validate` | Check the configuration and show what it declares. |
| `schema [--table T]` | Print the Parquet data dictionary. |
| `sample [--inbox DIR]` | Write demo extracts seeded with every break type. |
| `ingest [--source S] [--mode M]` | Load feeds into the entry store. |
| `run [--from P] [--to P] [--as-of D]` | Reconcile; `--report`, `--json`, `--fail-on-break`. |
| `status` | Row counts, file counts and size per dataset. |
| `runs` / `prune --keep N` | Run registry and history management. |
| `subnominal [--breaks-only]` | Subnominal position for a stored run. |
| `breaks [--type T] [--severity S] [--csv F]` | Filter the exception list. |
| `documents [--unmatched]` | Line level detail for a stored run. |
| `entries [--summary]` | What is in the canonical store. |
| `report [--output DIR]` | Re-export a stored run to Excel/CSV. |

Commands that read a run default to the latest; pass `--run` for an older one.

Exit codes: `0` clean, `1` breaks exist (with `--fail-on-break`), `2` a
configuration, ingest or scope error, `3` the proof failed.

---

## Tests

```bash
python -m pytest -q        # 171 tests
```

The suite covers money rounding and reference normalisation, every matching
stage and cardinality, the Parquet layout and write modes, break
classification, and the CLI end to end. The central invariant — that the
breaks add back to the difference — is asserted on hand-built cases, on the
demo dataset and on randomised data across several seeds.

---

## Adapting this to another nominal

Copy `config/nominal_17029.yaml`, change `nominal`, the sources and the
subnominal list, and point `storage.root` somewhere of its own. Nothing in the
engine is specific to 17029.
