"""Prove a frozen build does the real work, not just the metadata commands.

Called by CI with the path to the executable.  It writes the three required
inputs, registers them, runs a month, and fails unless the month ties to the
cent and the reports are written.  A build that answers ``--version`` but
cannot parse a pipe-delimited extract or write Parquet is not a build worth
publishing.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

OF = (
    "Nominal\tSub Nominal\tFinancial Period\tFinancial Year\tAccounted Value\t"
    "Entered Value\tCurrency\tSource Module\tCategory\tBatch Source\t"
    "Book/Document Number\tInvoice Id\tInvoice Date\tDocument Seq Name\t"
    "Reconciliation Code\tCost Center\n"
    "17029\tM692\tAUG\t2026\t-500.00\t-500.00\tAED\tPayables\tInvoice\tRAPID\t"
    "JV-1\t\t\tRAPPSC\tRC-1\tCC1\n"
)
SLP = (
    "Reference No|Fin. Year|JV Source|Other Reference|Account Code|Cost Centre|"
    "Reco. Code|Currency Code|Amount|Amount in Default Currency|FTN Date\n"
    "R1|26-27|PAX Level2|176/TKT1001/26-27|17029692|CC01|RC-1|AED|-500.00|"
    "-500.00|15-AUG-2026\n"
)
CCD = (
    "Carrier Numeric Code|Document Number|Invoice/Credit Note|Billing Currency|"
    "Billed Amount|Sale/Refund|Transaction Date|Process Date|File Name|"
    "Charge Currency|Charge Amount|Payment Reference|Order Reference|"
    "Payment Method|Acquirer Account\n"
)


def main(binary: str) -> int:
    # Resolved before anything runs: each command runs with cwd set to the
    # temporary directory, where a relative path to the build would not exist.
    executable = str(Path(binary).resolve(strict=True))
    repo = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as raw:
        work = Path(raw)
        config = (repo / "config" / "nominal_17029.yaml").read_text(encoding="utf-8")
        config = (
            config.replace("root: 'data'", f"root: '{(work / 'data').as_posix()}'")
            .replace(
                "raw_root: 'data/raw'", f"raw_root: '{(work / 'data/raw').as_posix()}'"
            )
            .replace(
                'output_dir: "reports"',
                f"output_dir: '{(work / 'reports').as_posix()}'",
            )
            .replace("cutover_period: null", 'cutover_period: "2026-08"')
        )
        (work / "conf.yaml").write_text(config, encoding="utf-8")
        (work / "of.txt").write_text(OF, encoding="utf-8")
        (work / "slp.txt").write_text(SLP, encoding="utf-8")
        (work / "ccd.csv").write_text(CCD, encoding="utf-8")

        # The cutover baseline, signed off as empty.  A period at or after the
        # cutover may not be released until the baseline is stated, because an
        # absent baseline is not a baseline of zero.
        from openpyxl import Workbook

        book = Workbook()
        book.active.append(
            ["Subnominal", "Document", "Origin Period", "Original AED",
             "Outstanding AED", "Class", "Source", "Currency", "Notes"]
        )
        book.save(work / "opening.xlsx")

        # A bare invocation must print the help: this is what someone who
        # double-clicks the executable sees, and it is the whole of what they
        # see, so it has to tell them what to do next.
        bare = subprocess.run(
            [executable], capture_output=True, text=True, cwd=work, timeout=120,
            stdin=subprocess.DEVNULL,
        )
        if bare.returncode != 2 or "a month, start to finish" not in bare.stdout:
            print(
                f"a bare invocation did not print the help "
                f"(exit {bare.returncode}):\n{bare.stdout}\n{bare.stderr}"
            )
            return 1

        def run(*args: str) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [executable, "-c", str(work / "conf.yaml"), *args],
                capture_output=True, text=True, cwd=work,
            )

        for name, kind in (("of.txt", "OF"), ("slp.txt", "SLP3209"),
                           ("ccd.csv", "CCD4009"), ("opening.xlsx", "OPENING")):
            done = run("register", str(work / name), "--type", kind,
                       "--coverage-start", "2026-08-01")
            if done.returncode != 0:
                print(f"registering {name} failed:\n{done.stdout}\n{done.stderr}")
                return 1

        # The opening baseline is admitted before the cutover month is released.
        done = run("admit-opening", "M692", "--authorised")
        if done.returncode != 0:
            print(f"admitting the baseline failed:\n{done.stdout}\n{done.stderr}")
            return 1

        done = run("--actor", "ci", "run", "M692", "2026-08",
                   "--release", "--authorised", "--report")
        print(done.stdout)
        print(done.stderr, file=sys.stderr)

        if "generation variance" not in done.stdout:
            print("the tie-out was not reported")
            return 1
        tie = [line for line in done.stdout.splitlines() if "generation variance" in line]
        if not tie or "0.00" not in tie[0]:
            print(f"the month did not tie exactly: {tie}")
            return 1
        if "released:" not in done.stdout:
            print("the month was not released")
            return 1

        parquet = list((work / "data").rglob("*.parquet"))
        reports = list((work / "reports").rglob("*.csv"))
        if not parquet:
            print("no Parquet was written")
            return 1
        if not reports:
            print("no reports were written")
            return 1
        print(f"ok: {len(parquet)} Parquet files, {len(reports)} report files")
        return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: smoke_cycle.py <path to the executable>")
        raise SystemExit(2)
    raise SystemExit(main(sys.argv[1]))
