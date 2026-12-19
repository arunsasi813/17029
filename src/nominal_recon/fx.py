"""Currency valuation (specification sections 3, 4.6 and 13).

A CCD document's AED value is its signed billed amount multiplied by the
consolidated rate for its **billing currency and the OF invoice month**.  Two
rules shape everything here:

* *"Required rate keys must be unique; missing or ambiguous rates are
  exceptions in computation, not zero or guessed rates."*
* *"No unapproved latest-rate fallback or silent rate assumption."*

So this module never reaches for a nearby month, never falls back to the most
recent rate, and never returns zero for a rate it does not have.  It returns
a finding instead, and the caller leaves the line unvalued and open.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import pandas as pd

from .config import ReconConfig
from .money import SCALE_AED, from_scaled, multiply_rate
from .reasons import Finding, make
from .schema import SCALE_RATE
from .storage import ParquetStore

#: The rate of the base currency against itself. Section 9 forbids guessing a
#: rate, but one unit of AED is one unit of AED: that is an identity, not an
#: assumption. It is still recorded as ``IDENTITY`` so a reader can see that
#: no rate record was consulted.
IDENTITY_RECORD = "IDENTITY"
IDENTITY_RATE_SCALED = 10**SCALE_RATE


@dataclass(frozen=True)
class Valuation:
    """What one currency conversion produced."""

    aed_scaled: int | None
    rate_scaled: int | None
    rate_record_id: str | None
    finding: Finding | None = None

    @property
    def valued(self) -> bool:
        return self.aed_scaled is not None

    @property
    def rate(self) -> Decimal | None:
        return from_scaled(self.rate_scaled, SCALE_RATE)


class RateBook:
    """The approved rates for a run, read once and then held immutable."""

    def __init__(self, frame: pd.DataFrame, cfg: ReconConfig) -> None:
        self.cfg = cfg
        self._rates: dict[tuple[str, str], list[tuple[int, str]]] = {}
        if frame is None or frame.empty:
            return
        for _, row in frame.iterrows():
            currency = _norm_currency(row.get("rate_currency"))
            month = row.get("rate_month")
            rate = row.get("rate_to_aed")
            record = row.get("rate_record_id")
            if currency is None or not month or rate is None or pd.isna(rate):
                continue
            self._rates.setdefault((currency, str(month)), []).append(
                (int(rate), str(record))
            )

    @classmethod
    def load(cls, store: ParquetStore, cfg: ReconConfig, *, months: Any = None) -> "RateBook":
        filters = None
        if months:
            wanted = [months] if isinstance(months, str) else list(months)
            filters = [("rate_month", "in", wanted)]
        frame = store.read("fx_rate", filters=filters, scaled=True)
        return cls(frame, cfg)

    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return sum(len(v) for v in self._rates.values())

    @property
    def keys(self) -> list[tuple[str, str]]:
        return sorted(self._rates)

    def rate_for(
        self,
        currency: Any,
        month: Any,
        *,
        subject: str | None = None,
        subnominal: str | None = None,
        period: str | None = None,
    ) -> Valuation:
        """The approved rate for a currency and month, or a finding."""
        code = _norm_currency(currency)
        key_month = None if month is None else str(month)

        if code is None or key_month is None:
            return Valuation(
                None,
                None,
                None,
                self._finding(
                    "FX_RATE_MISSING",
                    "a rate needs both a billing currency and an OF invoice month; "
                    "one of them is not supplied",
                    subject,
                    subnominal,
                    period,
                    {"currency": code, "month": key_month},
                ),
            )

        if code == _norm_currency(self.cfg.base_currency):
            exact = self._rates.get((code, key_month))
            if exact and len(exact) == 1:
                rate, record = exact[0]
                return Valuation(None, rate, record)
            return Valuation(None, IDENTITY_RATE_SCALED, IDENTITY_RECORD)

        candidates = self._rates.get((code, key_month))
        if not candidates:
            return Valuation(
                None,
                None,
                None,
                self._finding(
                    "FX_RATE_MISSING",
                    f"no approved rate for {code} in {key_month}; the line is left "
                    "unvalued rather than valued at a nearby month's rate",
                    subject,
                    subnominal,
                    period,
                    {"currency": code, "month": key_month},
                ),
            )
        if len(candidates) > 1:
            return Valuation(
                None,
                None,
                None,
                self._finding(
                    "FX_RATE_NONUNIQUE",
                    f"{len(candidates)} active rates for {code} in {key_month}; none "
                    "is applied until the reference input is corrected",
                    subject,
                    subnominal,
                    period,
                    {
                        "currency": code,
                        "month": key_month,
                        "records": "|".join(r for _, r in candidates),
                    },
                ),
            )
        rate, record = candidates[0]
        return Valuation(None, rate, record)

    def value(
        self,
        amount_scaled: int | None,
        amount_scale: int,
        currency: Any,
        month: Any,
        *,
        subject: str | None = None,
        subnominal: str | None = None,
        period: str | None = None,
    ) -> Valuation:
        """Value a signed source amount in AED.

        The multiplication is done in high-precision :class:`~decimal.Decimal`
        and rounded **once**, at the end.  Section 14: *"never round each
        subtotal just to eliminate variance."*
        """
        found = self.rate_for(
            currency, month, subject=subject, subnominal=subnominal, period=period
        )
        if found.finding is not None:
            return found
        if amount_scaled is None:
            # A missing amount is not zero, so it is not valued as zero either.
            return Valuation(None, found.rate_scaled, found.rate_record_id)
        aed = multiply_rate(
            amount_scaled,
            amount_scale,
            from_scaled(found.rate_scaled, SCALE_RATE),
            result_scale=SCALE_AED,
            rounding=self.cfg.rounding_mode,
        )
        return Valuation(aed, found.rate_scaled, found.rate_record_id)

    # ------------------------------------------------------------------

    def _finding(
        self,
        code: str,
        message: str,
        subject: str | None,
        subnominal: str | None,
        period: str | None,
        detail: dict[str, Any],
    ) -> Finding:
        return make(
            code,
            message,
            overrides=self.cfg.severity_overrides,
            target=subject,
            subnominal=subnominal,
            period=period,
            detail=detail,
        )


def _norm_currency(value: Any) -> str | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    token = str(value).strip().upper()
    return token or None
