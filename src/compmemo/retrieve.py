"""Candidate retrieval — load + filter the dataset.

The brief promises a synthetic dataset shipped via Notion. Until that
arrives, this loader handles CSV with a fixed-ish schema (records.csv in
data/synthetic/ ). The PropertyRecord pydantic model is the source of
truth; the loader does the minimum coercion.
"""

from __future__ import annotations

import csv
from datetime import date, datetime
from pathlib import Path
from typing import Iterable

from .models import PropertyRecord


def load_records(csv_path: str | Path) -> list[PropertyRecord]:
    """Load a CSV of property records. Missing optional fields become None.

    Required CSV columns:
        record_id, address, city, postal_code_prefix, property_class,
        lot_area_sqft, building_area_sqft, year_built

    Optional columns:
        bedrooms, bathrooms, condition, sale_price_cad, sale_date, sale_type
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"records CSV not found: {path}")

    records: list[PropertyRecord] = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append(_row_to_record(row))
    return records


def _coerce_int(v: str) -> int | None:
    v = (v or "").strip()
    if not v:
        return None
    try:
        return int(v)
    except ValueError:
        return None


def _coerce_float(v: str) -> float | None:
    v = (v or "").strip()
    if not v:
        return None
    try:
        return float(v)
    except ValueError:
        return None


def _coerce_date(v: str) -> date | None:
    v = (v or "").strip()
    if not v:
        return None
    try:
        return datetime.strptime(v, "%Y-%m-%d").date()
    except ValueError:
        return None


def _row_to_record(row: dict[str, str]) -> PropertyRecord:
    """Convert one CSV row into a PropertyRecord."""
    condition = (row.get("condition") or "fair").strip()
    if condition not in {"poor", "fair", "good", "excellent"}:
        condition = "fair"
    sale_type = (row.get("sale_type") or "unknown").strip()
    if sale_type not in {"arms_length", "non_arms_length", "foreclosure", "unknown"}:
        sale_type = "unknown"

    return PropertyRecord(
        record_id=row["record_id"].strip(),
        address=row["address"].strip(),
        city=row["city"].strip(),
        postal_code_prefix=row["postal_code_prefix"].strip().upper(),
        property_class=row["property_class"].strip(),  # type: ignore[arg-type]
        lot_area_sqft=float(row["lot_area_sqft"]),
        building_area_sqft=float(row["building_area_sqft"]),
        year_built=int(row["year_built"]),
        bedrooms=_coerce_int(row.get("bedrooms", "")),
        bathrooms=_coerce_float(row.get("bathrooms", "")),
        condition=condition,  # type: ignore[arg-type]
        sale_price_cad=_coerce_float(row.get("sale_price_cad", "")),
        sale_date=_coerce_date(row.get("sale_date", "")),
        sale_type=sale_type,  # type: ignore[arg-type]
    )


def filter_candidates(
    records: Iterable[PropertyRecord],
    subject: PropertyRecord,
    *,
    asof: date,
    same_city_only: bool = True,
    same_class_only: bool = True,
    max_months_old: int = 24,
    lot_area_band: float = 0.5,
    building_area_band: float = 0.5,
) -> list[PropertyRecord]:
    """Pre-filter the dataset down to candidates worth scoring.

    Scoring is O(n) and cheap, but for large datasets the pre-filter avoids
    wasting compute on obvious non-comps.
    """
    out: list[PropertyRecord] = []
    for r in records:
        if r.record_id == subject.record_id:
            continue
        if r.sale_price_cad is None or r.sale_date is None:
            continue  # not a comp
        months_old = (asof.year - r.sale_date.year) * 12 + (asof.month - r.sale_date.month)
        if months_old > max_months_old:
            continue
        if same_city_only and r.city.lower() != subject.city.lower():
            continue
        if same_class_only and r.property_class != subject.property_class:
            continue
        lot_lo = subject.lot_area_sqft * (1 - lot_area_band)
        lot_hi = subject.lot_area_sqft * (1 + lot_area_band)
        if not (lot_lo <= r.lot_area_sqft <= lot_hi):
            continue
        bld_lo = subject.building_area_sqft * (1 - building_area_band)
        bld_hi = subject.building_area_sqft * (1 + building_area_band)
        if not (bld_lo <= r.building_area_sqft <= bld_hi):
            continue
        out.append(r)
    return out
