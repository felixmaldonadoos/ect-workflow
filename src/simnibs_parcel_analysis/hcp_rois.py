"""Shared HCP ROI-level and hemisphere-specific identifier validation."""

from __future__ import annotations

import re

import pandas as pd


ROI_LEVELS = ("parcel", "cortex")
_ROI_IDENTIFIER = re.compile(r"^(lh|rh|lr)\.([^.]+)$")
_CORTEX_CODE = re.compile(r"^cortex_[1-9][0-9]*$")


def _validated_level(roi_level: str) -> str:
    if not isinstance(roi_level, str) or roi_level not in ROI_LEVELS:
        raise ValueError(f"roi_level must be parcel or cortex, got {roi_level!r}.")
    return roi_level


def resolve_roi_level(table: pd.DataFrame, *, default: str = "parcel") -> str:
    """Return one explicit table level, or the caller's default for legacy/empty tables.

    A present level column on a nonempty table must be complete and constant.
    Missing columns retain legacy parcel behavior unless another default is
    supplied. Empty tables use the supplied default because they have no rows
    from which to infer a level.
    """
    default = _validated_level(default)
    if not isinstance(table, pd.DataFrame):
        raise TypeError("table must be a DataFrame.")
    if table.columns.has_duplicates:
        raise ValueError("Table contains duplicate column names.")
    if table.empty or "roi_level" not in table:
        return default
    levels = table["roi_level"].tolist()
    for level in levels:
        _validated_level(level)
    observed = set(levels)
    if len(observed) != 1:
        raise ValueError(f"Table mixes roi_level values: {sorted(observed)!r}.")
    return levels[0]


def validate_roi_identifiers(rois, roi_level: str) -> None:
    """Validate hemisphere identifiers, including bilateral ``lr.CODE`` parcels.

    Cortex codes use the reserved ``cortex_<positive integer>`` namespace;
    parcel tables must not contain any identifier in that namespace. Repeated
    identifiers are allowed here because result tables repeat features across
    configurations; callers validate observation uniqueness separately.
    """
    roi_level = _validated_level(roi_level)
    if isinstance(rois, str):
        raise TypeError("rois must be an iterable of ROI identifiers, not one string.")
    for roi in rois:
        match = _ROI_IDENTIFIER.fullmatch(roi) if isinstance(roi, str) else None
        if match is None:
            raise ValueError(f"Invalid {roi_level} ROI identifier {roi!r}; expected lh.CODE, rh.CODE, or lr.CODE.")
        code = match.group(2)
        if not code or code != code.strip():
            raise ValueError(f"Invalid {roi_level} ROI identifier {roi!r}.")
        if roi_level == "cortex" and (match.group(1) == "lr" or _CORTEX_CODE.fullmatch(code) is None):
            raise ValueError(f"Cortex ROI {roi!r} must use cortex_<positive integer>.")
        if roi_level == "parcel" and code.startswith("cortex_"):
            raise ValueError(f"Parcel ROI {roi!r} uses the reserved cortex_ namespace.")
