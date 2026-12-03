"""Diagnostics for finite scalar electric fields on mesh elements."""

from __future__ import annotations

import numpy as np
import pandas as pd


def negative_field_summary(mesh, field_name: str = "magnE_mean") -> tuple[dict, pd.DataFrame]:
    """Return global/brain counts and negative counts by element type/tissue."""
    fields = [field for field in mesh.elmdata if field.field_name == field_name]
    if len(fields) != 1:
        raise ValueError(f"Expected one element {field_name} field; found {len(fields)}")
    values = np.asarray(fields[0].value).reshape(-1)
    if values.size != mesh.elm.nr:
        raise ValueError("Field size does not match the number of mesh elements.")
    if not values.size or not np.isfinite(values).all():
        raise ValueError(f"{field_name} must contain finite, nonempty values.")
    negative = values < 0
    brain = (mesh.elm.elm_type == 4) & np.isin(mesh.elm.tag1, [1, 2])
    summary = {"minimum": float(values.min()), "n_negative": int(negative.sum())}
    if brain.any():
        summary.update(brain_minimum=float(values[brain].min()), brain_n_negative=int((negative & brain).sum()))
    rows = []
    pairs = np.column_stack((mesh.elm.elm_type[negative], mesh.elm.tag1[negative]))
    for element_type, tag in np.unique(pairs, axis=0):
        mask = negative & (mesh.elm.elm_type == element_type) & (mesh.elm.tag1 == tag)
        rows.append({"element_type": int(element_type), "tissue_tag": int(tag),
                     "n_negative": int(mask.sum()), "minimum": float(values[mask].min())})
    return summary, pd.DataFrame(rows, columns=["element_type", "tissue_tag", "n_negative", "minimum"])
