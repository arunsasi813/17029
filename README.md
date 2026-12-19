# Nominal 17029 reconciliation

A Python reconciliation module for nominal **17029**, built to the Project 17029
functional and technical specification. It reconciles at two levels:

- **Subnominal level** — the generated signed AED detail must equal the net OF
  `Accounted Value` for the subnominal and period, **exactly**. There is no
  release tolerance.
- **Document level** — offsetting within the Exception Pool, within the same
  document and the same subnominal.

All backend data is stored as **Parquet**, partitioned, with money held as
`decimal128`. No part of the engine uses binary floating point for an
accounting decision.

The specification also describes an HTML review application. That is a separate
deliverable and is not part of this module; the module is driven by its Python
API and its command line.

---

## What it does

The drill-down the specification asks for is subnominal → source file or
business batch → document → source line, and every generated line carries the
lineage to walk back up it.

**Nine processing stages** (specification section 14):

| Stage | What happens |
|---|---|
| 1 Intake | Register a file version; hash it; hold, supersede or add a batch |
| 2 Validate and stage | Parse, reject rows with reasons, stage to Parquet |
| 3 OF control | Sum net OF `Accounted Value` before anything is joined |
| 4 Generate | Five branches: SLP3209, CCD4009, IT Exchange, Manual Invoice, Spreadsheet |
| 5 Invoice match | Walk the CCD ladder for each unresolved invoice |
| 6 Independent control | Tie generated detail to the OF control, exactly |
| 7 Propose | Derive offset proposals without moving anything |
| 8 Publish | Release the period into the Exception Pool, atomically |
| 9 Operate | Offsets, Exchange Impact, next-month tagging |

### The subnominal tie

Nothing is released unless the month ties to the cent. `release_tolerance_aed`
is a read-only property that always returns zero, not a setting, so no
configuration can introduce a tolerance by accident.

### The CCD invoice ladder

Current month → previous month → next month → older official files, newest
first. The search stops when an invoice ties. A missing rung is **named**
(`NEXT_CCD_NOT_AVAILABLE`) rather than substituted with a half-month interim
file. Lines sharing an approved business key are collapsed to one — within a
month and across the whole accumulated set, so a business row present in two
monthly extracts is not counted twice.

### Document-level offsetting

Automatic offsetting is confined to the same document, the same normalised
class, and a residual inside the configured level. Everything else needs an
approver, and a special source (Spreadsheet, Manual, Receivables, anything
classed `Others`) never auto-clears even at a zero residual. An `AUTO-`
identifier is reserved for a clear with no human in it; a group a person
approved is `MAN-`, however it was proposed.

Clearing moves no money: the cleared lines keep their amounts for audit, and the
residual becomes one open carry line. The pool's open balance is unchanged, and
the residual is recorded as signed daily **Exchange Impact**, dated by the
business day the offset actually happened in `Asia/Dubai` — not by the period it
cleared.

---

## Install

**A standalone executable** — nothing to install, Python included:

| Platform | Download |
|---|---|
| Windows x64 | [recon17029-windows-x64.exe](https://github.com/arunsasi813/17029/releases/download/v0.2.0/recon17029-windows-x64.exe) |
| Linux x64 | [recon17029-linux-x64](https://github.com/arunsasi813/17029/releases/download/v0.2.0/recon17029-linux-x64) |

Both are built by [CI](.github/workflows/build-executable.yml) on their own
platform — PyInstaller cannot cross-build — and each is published only after
the full test suite and a real reconciliation cycle have run against the
frozen binary. Releases: https://github.com/arunsasi813/17029/releases

**Or as a Python package:**

```bash
pip install -e .
```

Python 3.10+. Depends on pandas, pyarrow, numpy, PyYAML and openpyxl.

## Use

On Windows, `recon17029` below is `recon17029-windows-x64.exe`.

```bash
# What is configured, and which decisions are still open
recon17029 config
recon17029 status

# Register the month's inputs
recon17029 register of_aug.txt     --type OF      --coverage-start 2026-08-01
recon17029 register slp_aug.txt    --type SLP3209 --coverage-start 2026-08-01
recon17029 register ccd_aug.csv    --type CCD4009 --coverage-start 2026-08-01
recon17029 register it_aug.xlsx    --type IT_EXCHANGE --coverage-start 2026-08-01

recon17029 manifest        # every version and its state
recon17029 rejects         # rejected rows with their reasons

# Sign off the cutover baseline before releasing the cutover month
recon17029 admit-opening M692 --authorised

# Compute, then release once the control passes
recon17029 run M692 2026-08 --report
recon17029 --actor finance.lead run M692 2026-08 --release --authorised

# Where the subnominal stands
recon17029 position M692 2026-08
recon17029 pool M692
recon17029 propose M692
recon17029 impact M692

# Next-month tagging over interim data
recon17029 tag 2026-10
```

Exit codes: `0` the control passed, `1` a control failed or the run was blocked,
`2` a usage error. A failed control never exits zero, so a scheduler cannot
mistake it for success.

From Python:

```python
from nominal_recon import Engine

engine = Engine.open("config/nominal_17029.yaml", actor="finance.lead")
cycle = engine.run_cycle("M692", "2026-08", release=True, authorised=True)
print(cycle.generation.tie_out.variance_scaled)   # 0, or it did not release
```

---

## Safe defaults

Specification section 22 names the behaviours that must ship disabled. They do:

| Setting | Ships as | Why |
|---|---|---|
| `thresholds.auto_offset_enabled` | `false` | No automatic clearing until an owner enables it |
| `ccd.cross_month_enabled` | `false` | No cross-month accumulation without an approved rule |
| `receivables_enabled` | `false` | The Receivables source is not yet agreed |
| `release.corrections_enabled` | `false` | A released period is not replaced casually |
| `thresholds.auto_offset_horizon` | `new_lines_only` | Automatic proposals do not reach back over history |
| `release_tolerance_aed` | `0`, permanently | A property, not a setting |

Eight decisions the specification leaves open are listed rather than guessed;
`recon17029 config` prints them with the section each comes from.

## Reason codes

Twenty-six codes, each with a description, a default severity and a next
action. Twenty-two are the specification's own; four are marked
`extension=True` so an extension beyond the specification is never mistaken for
part of it. `BLOCK` stops a release, `WARN` does not, and the severity of any
code can be overridden in configuration.

```bash
recon17029 reasons
```

## Storage

```bash
recon17029 tables     # 24 tables with their partitions
recon17029 columns    # 413 columns, each described
```

Every partition key is a non-null string: an integer key reads back from a
Parquet dataset as a dictionary array that pandas cannot convert. Writes are
staged and promoted by atomic rename, and `store.transaction(tables)` rolls
several tables back together, so a half-written release cannot be read as a
whole one.

### Money

Source text is parsed straight to `Decimal`, carried in memory as `int64`
scaled by a declared power of ten, and stored as `decimal128`. A binary float
reaching a monetary column is refused outright, in the schema and in the
reports.

A blank amount parses to `None`, never `0`, and displays as `Not supplied` —
section 13 is explicit that a missing figure is not a zero.

A thousands separator is only stripped where the declared number format puts
one. `1,23` under the default format is a rejection, not `123`: a source that
writes a decimal comma would otherwise have its figures multiplied by a hundred.

## Concurrency

Mutable rows carry a `row_version`. A commit checks the versions it was
proposed against and is refused with `StaleWriteError` if any has moved, so two
reviewers deciding overlapping items produce exactly one financial commit. A
proposal has exactly one current row, whatever its status.

---

## Tests

```bash
pytest
```

252 tests. Among them the eighteen acceptance scenarios of specification
section 20, in `tests/test_acceptance.py`, each named for the scenario it
covers.

Two of those are partly environmental. **T17** also needs a worker stopped
mid-import and an approved backup restored; **T18** needs production-shaped
volume with measured latency against agreed targets. What is testable here —
that unreleased work is invisible, that a retry duplicates nothing, that a
failed write publishes nothing, and that 2,000 lines clear exactly once each —
is tested. The rest is a skipped test that says what the deployment's own
acceptance run must cover, rather than a green tick for work nobody did.

## Layout

```
config/nominal_17029.yaml   Subnominals, thresholds, sources, open decisions
.github/workflows/          Builds the executables and publishes the release
packaging/                  The PyInstaller build and its smoke test
src/nominal_recon/
  money.py                  Exact fixed-point money; floats refused
  reasons.py                The reason code register and findings
  schema.py                 24 Parquet tables, every column described
  config.py                 Configuration and the safe defaults
  storage.py                The Parquet store, versions and transactions
  parsers/                  The eight source parsers
  intake.py                 File versions, duplicates, upload safety
  fx.py                     Approved monthly rates; no nearby-month fallback
  ccd_match.py              The invoice ladder
  generation.py             The five branches and the OF tie-out
  offsets.py                Offsetting, approval routing, Exchange Impact
  release.py                Release, roll-forward, the running position
  tagging.py                Next-month document tagging
  engine.py                 The nine-stage cycle
  report.py                 Thirteen review and control reports
  cli.py                    The command line
tests/                      252 tests, including T01-T18
```

## Scope

Only the **Exception** subnominal workflow is implemented, because only that
workflow is specified. A **Credit** subnominal is configured and listed but is
never routed through the Exception engine (rule CRD-01); asking the generator
for one is refused.

The specification proposes PostgreSQL for the shared multi-user workflow state
alongside partitioned Parquet for the data. This module stores everything in
Parquet, as asked. Optimistic concurrency and atomic multi-table writes are
implemented here; a deployment serving many concurrent reviewers through the
HTML application would still want the shared workflow store section 9
describes, and `storage.py` says so where it matters.
