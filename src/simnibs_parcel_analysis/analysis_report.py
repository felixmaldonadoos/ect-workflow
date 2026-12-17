"""Read-only review of saved, atlas-agnostic correlation and regression results.

Only final aggregate tables are read. No clinical masters or numerical fitting
modules are imported. The generated HTML works offline using its embedded data.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
import csv
from datetime import datetime
from hashlib import sha256
import html
import importlib.util
from itertools import chain
import json
import math
from os import PathLike
from pathlib import Path
import re
from statistics import median
from zoneinfo import ZoneInfo


NORMALIZATION_FIELDS = ("normalization_method", "normalization_column", "normed_global_field")
HTML_CHUNK_BYTES = 4 * 1024 * 1024
CONFIG = ("asf", "dataset_root", *NORMALIZATION_FIELDS, "model_type_dir", "step", "threshold", "field_name")
FIT_KEY = ("configuration_id", "sex_effect_choice", "feature_id", "model_id")
MODEL_FIELDS = ("link_function", "distribution_family", "fit_backend", "backend_version", "estimation_convention",
                "coefficient_scale", "inference_method")
MODEL_DIMENSIONS = ("link_function", "distribution_family", "fit_backend")
FORMULA_FIELDS = ("formula_name", "full_formula", "null_formula")
PREDICTION_NUMBERS = ("fitted_mean_min", "fitted_mean_max", "residual_mean", "residual_rmse", "residual_min", "residual_max",
                      "prediction_below_bound_count", "prediction_above_bound_count", "prediction_outside_bounds_count")
PREDICTION_FLAGS = ("prediction_bounds_available", "likelihood_valid", "inference_valid")
DIAGNOSTIC_NUMBERS = ("sex_variance", "residual_variance", "projected_score", "optimization_attempts",
                      "optimizer_iterations", "invalid_optimizer_trials", "optimizer_polish_attempts",
                      "optimizer_polish_iterations", "optimizer_polish_total_iterations", "boundary_variance_score",
                      "observed_information_min_scaled_eigenvalue",
                      "information_min_scaled_eigenvalue", "fixed_covariance_min_scaled_eigenvalue")
DIAGNOSTIC_FLAGS = ("sex_variance_boundary", "any_variance_boundary", "random_effects_covariance_singular",
                    "optimizer_success", "validated_convergence", "boundary_candidate_selected", "boundary_kkt_valid")
DIAGNOSTIC_TEXT = ("error_type", "optimizer_method", "optimizer_message", "optimizer_polish_message", "selected_candidate_kind")
FEATURE_FIELDS = ("network", "network_id", "sampling_domain", "atlas_label", "KEYVALUE", "HEMISPHERE")
MISSING_COUNTS = ("n_input", "n_missing", "n_dropped")
COHORT_FIELDS = ("cohort_id", "cohort_sha256", "sample_cohort_id")
VIEW_FIELDS = ("analysis", "atlas", "roi_level", "roi_statistic", "roi", "roi_name", "hemi", *FEATURE_FIELDS,
               *CONFIG, "outcome", "n", "n_people", *MISSING_COUNTS, *COHORT_FIELDS, "source_table", "source_row")
FDR_DESCRIPTION = (
    "Spearman: one family per outcome and field across all included masters, configurations, "
    "and raw/scaled values; ordinary and permutation p-values adjusted separately. "
    "Regression: one family per outcome, field, and coefficient term across all included "
    "masters, configurations, formulas, links, and sex models with available valid inference. "
    "Families are fixed before browser filtering; unavailable p-values are not imputed."
)


def number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def boolean(value):
    if value is True or str(value).lower() in ("true", "yes"):
        return True
    if value is False or str(value).lower() in ("false", "no"):
        return False
    # Pandas can promote optional boolean columns to 0.0/1.0 in mixed tables.
    # Missing and other numeric values remain unknown, never truthy by default.
    text = str(value)
    if re.fullmatch(r"\+?0*1(?:\.0+)?", text):
        return True
    if re.fullmatch(r"[+-]?0+(?:\.0+)?", text):
        return False
    return None


def _inference_diagnostics(rows):
    """Split unavailable Wald inference without changing saved fit validity."""
    failed = [row for row in rows if row["status"] != "ok"]
    return {
        "n_converged_without_wald": sum(row.get("converged") is True for row in failed),
        "n_not_converged": sum(row.get("converged") is False for row in failed),
        "n_convergence_unknown": sum(row.get("converged") is None for row in failed),
    }


def _hash(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _key(row, columns):
    return tuple(str(row.get(column, "")) for column in columns)


def _unique(rows, columns, label):
    seen = set()
    for row in rows:
        key = _key(row, columns)
        if key in seen:
            raise ValueError(f"Duplicate {label}: {key}")
        seen.add(key)


def _write_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row)) or ["analysis"]
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list))
                             else value for key, value in row.items()})


def _inline_json(value):
    # ASCII escapes keep lengths in bytes and prevent HTML script terminators.
    encoded = json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    return encoded.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")


def _report_chunks(payload, limit):
    """Stream newline-delimited [table, record] pairs in bounded ASCII blocks."""
    parts = []
    used = 0
    for table, rows in payload.items():
        for row in (rows,) if table == "summary" else rows:
            line = _inline_json((table, row)) + "\n"
            start = 0
            while start < len(line):
                piece = line[start:start + limit - used]
                parts.append(piece)
                start += len(piece)
                used += len(piece)
                if used == limit:
                    yield "".join(parts)
                    parts = []
                    used = 0
    if parts:
        yield "".join(parts)


def _write_html(path, template, title, payload):
    before, marker, after = template.partition("__REPORT_SCRIPTS__")
    if not marker or "__REPORT_TITLE__" not in template:
        raise ValueError("Report HTML template is missing its data/title placeholders.")
    chunks = _report_chunks(payload, HTML_CHUNK_BYTES)
    first = next(chunks)
    escaped = html.escape(title, quote=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(before.replace("__REPORT_TITLE__", escaped))
        stream.write('<script id="report-data" type="application/json">')
        if len(first) < HTML_CHUNK_BYTES:
            stream.write(_inline_json(payload))
            stream.write("</script>")
        else:
            stream.write('{"format":"report-json-lines-v1"}</script>')
            for chunk in chain((first,), chunks):
                stream.write('\n<script class="report-chunk" type="text/plain">')
                stream.write(chunk)
                stream.write("</script>")
        stream.write(after.replace("__REPORT_TITLE__", escaped))


def _saved_text(value):
    """Treat explicit numeric CSV missing markers as absent optional metadata."""
    if value is None or str(value) in ("", "NaN", "nan"):
        return None
    return str(value)


def _normalization_metadata(raw, registry, manifest, *, fit=None):
    """Resolve saved effective normalization without reading source masters.

    Older tables may describe division without naming its divisor. Keep those
    flags unknown rather than interpreting missing metadata as an unscaled field.
    """
    sources = (raw, fit or {}, manifest, manifest.get("settings", {}), registry)
    descriptors = {}
    for name in ("normalization_method", "normalization_column"):
        values = {_saved_text(source.get(name)) for source in sources}
        values -= {None, "unknown"}
        if len(values) > 1:
            raise ValueError(f"Conflicting saved {name} metadata: {sorted(values)}")
        descriptors[name] = next(iter(values), "unknown" if name == "normalization_method" else "")
    flags = set()
    for source in sources:
        saved = _saved_text(source.get("normed_global_field"))
        if saved is None:
            continue
        flag = boolean(saved)
        if flag is None:
            raise ValueError(f"Invalid saved normed_global_field flag: {saved!r}")
        flags.add(flag)
    if len(flags) > 1:
        raise ValueError("Conflicting saved normed_global_field flags")
    # Explicit custom predictors can intentionally span source field_name rows.
    # The requested analysis field determines their normalization divisor.
    field_sources = (manifest.get("settings", {}), manifest.get("arguments", {}), *sources)
    field = next((_saved_text(source.get("field_name")) for source in field_sources
                  if _saved_text(source.get("field_name"))), None)
    method, column = descriptors["normalization_method"], descriptors["normalization_column"]
    inferred = None
    if method == "none":
        inferred = False
    elif column and field:
        if column != f"{field}_brain_mean":
            inferred = False
        elif method == "divide":
            inferred = True
    if flags and inferred is not None and next(iter(flags)) != inferred:
        raise ValueError("Saved normed_global_field flag conflicts with normalization method/divisor")
    descriptors["normed_global_field"] = next(iter(flags), inferred)
    return descriptors


def _model_metadata(raw, registry, manifest, *, fit=None, null=False):
    """Resolve saved model descriptors without rewriting legacy source tables.

    Explicit descriptors must agree at every layer. Only the two historical
    Gaussian backends are allowed to infer an absent identity link.
    """
    sex = raw.get("sex_effect_choice") or (fit or {}).get("sex_effect_choice")
    models = manifest.get("models", {}).get(sex, {})
    spec = models.get("null" if null else "full", {})
    settings = manifest.get("fit_settings", {}).get(sex, {})
    sources = [raw, fit or {}, spec, settings, manifest, manifest.get("arguments", {}), registry]
    resolved = {}
    for field in MODEL_FIELDS:
        values = {_saved_text(source.get(field)) for source in sources
                  if _saved_text(source.get(field)) not in (None, "unknown")}
        if field == "backend_version":
            # Preserve integer version semantics after CSV numeric promotion.
            values = {value.split(".", 1)[0] if re.fullmatch(r"\d+\.0+", value) else value for value in values}
        if len(values) > 1:
            raise ValueError(f"Conflicting regression {field} in {registry['analysis']}: {sorted(values)}")
        if values:
            resolved[field] = values.pop()
    backend = resolved.get("fit_backend")
    link = resolved.get("link_function")
    if link is None:
        if backend not in ("ols", "mixedlm"):
            raise ValueError(f"Missing link_function for unknown regression backend in {registry['analysis']}: {backend}")
        link = "identity"
    if link not in ("identity", "log"):
        raise ValueError(f"Unsupported saved regression link_function in {registry['analysis']}: {link}")
    family = resolved.get("distribution_family", "gaussian" if backend in ("ols", "mixedlm") else None)
    if family != "gaussian":
        raise ValueError(f"Unsupported or missing regression distribution_family in {registry['analysis']}: {family}")
    if backend in ("ols", "mixedlm") and link != "identity":
        raise ValueError(f"Regression backend {backend} conflicts with link_function={link} in {registry['analysis']}")
    if backend == "scipy_gaussian_log_ml" and link != "log":
        raise ValueError(f"Regression backend {backend} conflicts with link_function={link} in {registry['analysis']}")
    reml_values = set()
    for source in sources:
        if _saved_text(source.get("reml")) is not None:
            flag = boolean(source["reml"])
            if flag is None:
                raise ValueError(f"Invalid regression reml metadata in {registry['analysis']}")
            reml_values.add(flag)
        method = source.get("fit_method")
        if method in ("ML", "REML"):
            reml_values.add(method == "REML")
    if len(reml_values) > 1:
        raise ValueError(f"Conflicting regression ML/REML metadata in {registry['analysis']}")
    reml = next(iter(reml_values), None)
    if reml and (link == "log" or backend == "ols"):
        raise ValueError(f"REML conflicts with regression backend/link in {registry['analysis']}")
    if link == "identity" and reml is not None:
        convention = "gaussian_reml" if reml else "gaussian_ml"
        if resolved.get("estimation_convention", convention) != convention:
            raise ValueError(f"Conflicting regression estimation_convention and ML/REML metadata in {registry['analysis']}")
        resolved["estimation_convention"] = convention
    scale = "log_mean_cgi_change" if link == "log" else "cgi_change"
    if resolved.get("coefficient_scale", scale) != scale:
        raise ValueError(f"Conflicting regression coefficient_scale in {registry['analysis']}")
    resolved.update(link_function=link, distribution_family=family, fit_backend=backend or "unknown", coefficient_scale=scale)
    resolved.setdefault("estimation_convention", "unknown")
    resolved.setdefault("inference_method", "asymptotic_normal_wald" if backend in ("ols", "mixedlm") else "unknown")
    resolved.setdefault("backend_version", "legacy" if backend in ("ols", "mixedlm") else "unknown")
    return resolved


def _formula_metadata(raw, registry, manifest, *, fit=None, null=False):
    """Keep display labels separate from the actual saved full/null formulas."""
    raw = {key: value if _saved_text(value) is not None else None for key, value in raw.items()}
    fit = {key: value if _saved_text(value) is not None else None for key, value in (fit or {}).items()}
    sex = raw.get("sex_effect_choice") or fit.get("sex_effect_choice")
    models = manifest.get("models", {}).get(sex, {})
    full_spec, null_spec = models.get("full", {}), models.get("null", {})
    arguments = manifest.get("arguments", {})
    by_sex = manifest.get("formula_options_by_sex", {})
    options = by_sex.get(sex, manifest.get("formula_options", {}))
    requested_full = options.get("formula") or (arguments.get("formula") if sex not in by_sex else None)
    requested_null = options.get("null_formula") or (arguments.get("null_formula") if sex not in by_sex else None)
    names = {str(source["formula_name"]) for source in (raw, fit, manifest, arguments, registry)
             if source.get("formula_name") not in (None, "")}
    if len(names) > 1:
        raise ValueError(f"Conflicting regression formula_name in {registry['analysis']}: {sorted(names)}")
    # Specs/status contain canonical fitted formulas; requested CLI text can
    # differ in aliases, whitespace or intercept spelling and is only fallback.
    full_formula = (fit.get("full_formula") or raw.get("full_formula")
                    or (None if null else raw.get("fixed_formula") or raw.get("formula"))
                    or full_spec.get("full_formula") or full_spec.get("fixed_formula")
                    or requested_full or "")
    null_formula = (fit.get("null_formula") or raw.get("null_formula")
                    or null_spec.get("null_formula") or null_spec.get("fixed_formula")
                    or full_spec.get("null_formula")
                    or (raw.get("fixed_formula") or raw.get("formula") if null else None)
                    or requested_null or "")
    return {"formula_name": next(iter(names), ""), "full_formula": full_formula, "null_formula": null_formula}


class _Reader:
    def __init__(self):
        self.sources = {}
        self.warnings = []
        self.provenance = []
        self.analysis_roots = {"spearman": {}, "lmm": {}}

    def _record(self, path):
        path = path.resolve()
        self.sources[str(path)] = {"path": str(path), "sha256": _hash(path), "bytes": path.stat().st_size}

    def json(self, path):
        self._record(path)
        with path.open(encoding="utf-8") as stream:
            return json.load(stream)

    def csv(self, path, delimiter=",", *, allow_blank=False, required_columns=()):
        self._record(path)
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream, delimiter=delimiter)
            if allow_blank and not reader.fieldnames and not stream.read().strip("\r\n"):
                # Historical all-failed fits wrote DataFrame().to_csv(), a
                # newline with no header. The source remains hashed above.
                return []
            if (not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames))
                    or any(not name.strip() for name in reader.fieldnames)):
                raise ValueError(f"Missing or duplicate CSV columns: {path}")
            if missing := set(required_columns) - set(reader.fieldnames):
                raise ValueError(f"Missing required CSV columns {sorted(missing)}: {path}")
            rows = list(reader)
        if any(None in row for row in rows):
            raise ValueError(f"Malformed CSV record: {path}")
        return rows

    def analyses(self, root, kind):
        marker = "spearman.csv" if kind == "spearman" else "fit_status.csv"
        if not root.is_dir():
            raise ValueError(f"{kind} run directory does not exist: {root}")
        registry = root / "analyses.tsv" if (root / "analyses.tsv").is_file() else root / "masters.tsv"
        if registry.is_file():
            rows = self.csv(registry, "\t")
            for row in rows:
                if not all(row.get(key) for key in ("atlas", "roi_statistic", "master_path")):
                    raise ValueError(f"Registry requires atlas, roi_statistic, master_path: {registry}")
                row.setdefault("analysis", f"{row['atlas']}_{row['roi_statistic']}")
                if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", row["analysis"]):
                    raise ValueError(f"Unsafe analysis directory name: {row['analysis']}")
            _unique(rows, ("analysis",), "registry analysis")
            base = root if kind == "spearman" else root / "lmm"
            analyses = [(base / row["analysis"], row) for row in rows]
        else:
            base = root / "lmm" if kind == "lmm" and (root / "lmm").is_dir() else root
            folders = [base] if (base / marker).is_file() else sorted(p.parent for p in base.glob(f"*/{marker}"))
            analyses = [(folder, {"analysis": folder.name}) for folder in folders]
        for _, registry_row in analyses:
            name = registry_row["analysis"]
            if name in self.analysis_roots[kind]:
                raise ValueError(
                    f"Duplicate {kind} analysis name across run directories: {name}: "
                    f"{self.analysis_roots[kind][name]} and {root}"
                )
            self.analysis_roots[kind][name] = root
        return analyses

    def provenance_row(self, kind, folder, registry, manifest, status):
        source = manifest.get("inputs", {}).get("master_path", {}) if kind == "lmm" else {}
        record = {
            "kind": kind, "analysis": registry["analysis"], "atlas": registry.get("atlas") or manifest.get("atlas", ""),
            "roi_statistic": registry.get("roi_statistic", manifest.get("roi_statistic", "mean")),
            "status": status, "result_directory": str(folder),
            "source_master_path": source.get("path", manifest.get("source_master_path", registry.get("master_path", ""))),
            "source_master_sha256": source.get("sha256", manifest.get("source_master_sha256", "")),
            "source_master_match": "unpaired", "paired_analysis": "",
        }
        if kind == "lmm":
            record.update(outcome=manifest.get("outcome", ""),
                          models=manifest.get("models", {}),
                          observation_unit=manifest.get("observation_unit", "unknown"),
                          patient_random_effect=manifest.get("patient_random_effect"),
                          courses_assumed_independent=manifest.get("courses_assumed_independent"))
        else:
            record.update(sample_unit=manifest.get("sample_unit", "unknown"),
                          samples_assumed_independent=manifest.get("samples_assumed_independent"),
                          covariate_adjustment=manifest.get("covariate_adjustment", "unknown"))
        self.provenance.append(record)
        if status != "complete":
            self.warnings.append(f"{kind}/{registry['analysis']}: saved analysis status is {status}.")
        return record


def _canonical(raw, registry, manifest, kind):
    statistic = str(raw.get("roi_statistic") or registry.get("roi_statistic") or manifest.get("roi_statistic") or "mean")
    if registry.get("roi_statistic") and statistic != registry["roi_statistic"]:
        raise ValueError(f"ROI statistic disagrees with registry: {registry['analysis']}: {statistic}")
    analysis = registry["analysis"]
    if registry.get("atlas") and manifest.get("atlas") and registry["atlas"] != manifest["atlas"]:
        raise ValueError(f"Atlas disagrees between run manifest and registry: {analysis}")
    # Registry atlas names are user-chosen output labels; source feature_atlas
    # labels can legitimately differ from them.
    atlas = registry.get("atlas") or manifest.get("atlas") or raw.get("atlas") or raw.get("feature_atlas")
    if not atlas:
        name = analysis
        if kind == "lmm" and _model_metadata(raw, registry, manifest)["link_function"] == "log" and name.endswith("_log"):
            name = name[:-4]
        suffix = "_" + statistic
        atlas = name[:-len(suffix)] if name.endswith(suffix) else name
    roi = raw.get("feature_roi_org") if kind == "spearman" else raw.get("feature_id")
    if not roi and kind == "spearman":
        prefix = str(raw.get("field_name") or "magnE_mean") + "_"
        x = str(raw.get("x", ""))
        roi = x[len(prefix):] if x.startswith(prefix) else x
        if raw.get("value_type") == "scaled" and roi.startswith("scaled_"):
            roi = roi[len("scaled_"):]
    if not roi:
        raise ValueError(f"Missing ROI identifier in {analysis} {kind} result")
    result = {key: raw.get(key, "") for key in CONFIG}
    if kind == "lmm":
        result.update(_formula_metadata(raw, registry, manifest))
        result["model_id"] = raw.get("model_id", "")
    formula = result.get("full_formula")
    outcome = (formula.split("~", 1)[0].strip() if formula and "~" in formula else None) if kind == "lmm" else None
    result.update(analysis=analysis, atlas=atlas, roi_statistic=statistic, roi=roi,
                  roi_level=raw.get("roi_level") or raw.get("feature_roi_level") or "unknown",
                  roi_name=raw.get("feature_roi_name") or raw.get("roi_name") or roi,
                  hemi=raw.get("feature_hemi") or raw.get("hemi") or ("LH" if roi.startswith("lh.") else "RH" if roi.startswith("rh.") else "LR" if roi.startswith("lr.") else ""),
                  outcome=raw.get("y") or outcome or manifest.get("settings", {}).get("outcome") or manifest.get("outcome") or "unknown",
                  n=number(raw.get("n", raw.get("n_series"))), n_people=number(raw.get("n_people")))
    result.update(_normalization_metadata(raw, registry, manifest))
    result.update({key: raw.get(f"feature_{key}") or raw.get(key) or "" for key in FEATURE_FIELDS})
    result.update({key: number(raw.get(key)) for key in MISSING_COUNTS})
    result.update({key: raw.get(key) or "" for key in COHORT_FIELDS})
    if kind == "lmm" and raw.get("null_reference_id"):
        result["null_reference_id"] = raw["null_reference_id"]
    return result


def _describe_source(provenance, rows):
    for column in ("atlas", "roi_statistic"):
        values = {row[column] for row in rows}
        if len(values) > 1:
            raise ValueError(f"Multiple {column} values in one saved analysis: {provenance['analysis']}")
        if values:
            provenance[column] = next(iter(values))
    if rows:
        provenance.update({name: _same(rows, name) for name in NORMALIZATION_FIELDS})
        if provenance["normed_global_field"] == "varies":
            provenance["normed_global_field"] = None
        descriptors = {_key(row, NORMALIZATION_FIELDS): {name: row.get(name) for name in NORMALIZATION_FIELDS}
                       for row in rows}
        provenance["normalization_descriptors"] = [descriptors[key] for key in sorted(descriptors)]
    if provenance["kind"] == "lmm" and rows:
        for column in MODEL_FIELDS:
            provenance[column] = _same(rows, column)
        provenance["model_descriptors"] = [dict(zip(MODEL_FIELDS, values)) for values in sorted({_key(row, MODEL_FIELDS) for row in rows})]
        provenance["prediction_mean_basis"] = _same(rows, "prediction_mean_basis")
        provenance["fits_with_prediction_bounds_violations"] = sum((number(row.get("prediction_outside_bounds_count")) or 0) > 0 for row in rows)
        provenance["formula_name"] = _same(rows, "formula_name")
        fields = ("sex_effect_choice", *FORMULA_FIELDS)
        provenance["model_formulas"] = [dict(zip(fields, values)) for values in sorted({_key(row, fields) for row in rows})]


def _load_spearman(reader, root):
    full, view = [], []
    for folder, registry in reader.analyses(root, "spearman"):
        path = folder / "spearman.csv"
        manifest = reader.json(folder / "manifest.json") if (folder / "manifest.json").is_file() else {}
        provenance = reader.provenance_row("spearman", folder, registry, manifest,
                                           manifest.get("status", "unknown") if path.is_file() else "missing")
        if not path.is_file():
            continue
        rows = reader.csv(path)
        converted = []
        for line, raw in enumerate(rows, 2):
            record = _canonical(raw, registry, manifest, "spearman")
            record.update(value_type=raw.get("value_type") or "raw", source_table=str(path), source_row=line,
                          status=raw.get("status") or "ok", reason=raw.get("reason") or "")
            for key in ("rho", "p_value", "p_permutation"):
                record[key] = number(raw.get(key))
            # This descriptive quantity is defined by the saved correlation;
            # derive it in memory for legacy tables and stale copied columns.
            record["r_squared"] = record["rho"] * record["rho"] if record["rho"] is not None else None
            for key in ("p_value", "p_permutation"):
                if record[key] is not None and not 0 <= record[key] <= 1:
                    raise ValueError(f"Invalid {key} at {path} row {line}")
            record.update(q_value=None, q_permutation=None,
                          source_master_path=provenance["source_master_path"],
                          source_master_sha256=provenance["source_master_sha256"])
            converted.append(record)
            full.append({**raw, **record})
        _unique(converted, ("atlas", "roi_level", "roi_statistic", "roi", *CONFIG, "outcome", "value_type"),
                f"Spearman hypothesis in {path}")
        if manifest.get("n_hypotheses") is not None and int(manifest["n_hypotheses"]) != len(rows):
            reader.warnings.append(f"Spearman/{registry['analysis']}: manifest hypothesis count differs from table.")
        _describe_source(provenance, converted)
        view.extend(converted)
    return full, view


def _load_lmm(reader, root):
    full_fits, full_coefs, full_aic, view = [], [], [], []
    for folder, registry in reader.analyses(root, "lmm"):
        manifest = reader.json(folder / "run.json") if (folder / "run.json").is_file() else {}
        summary = reader.json(folder / "summary.json") if (folder / "summary.json").is_file() else {}
        provenance = reader.provenance_row("lmm", folder, registry, manifest, summary.get("status", "incomplete"))
        path = folder / "fit_status.csv"
        if not path.is_file():
            reader.warnings.append(f"lmm/{registry['analysis']}: final fit_status.csv is missing; intermediate fits were not substituted.")
            continue
        rows = reader.csv(path)
        _unique(rows, FIT_KEY, f"LMM fit in {path}")
        by_key = {}
        configs = {item["configuration_id"]: item for item in manifest.get("configurations", [])}
        for line, raw in enumerate(rows, 2):
            if not all(raw.get(key) for key in FIT_KEY[:3]):
                raise ValueError(f"Missing LMM fit key at {path} row {line}")
            configuration = configs.get(raw["configuration_id"], {})
            context = {**manifest.get("feature_metadata", {}).get(raw["feature_id"], {}),
                       **configuration, **raw}
            context.update(_normalization_metadata(raw, registry, manifest, fit=configuration))
            record = _canonical(context, registry, manifest, "lmm")
            record.update(_model_metadata(raw, registry, manifest))
            record.update({key: number(raw.get(key)) for key in PREDICTION_NUMBERS})
            record.update({key: boolean(raw.get(key)) for key in PREDICTION_FLAGS})
            record.update({key: number(raw.get(key)) for key in DIAGNOSTIC_NUMBERS})
            record.update({key: boolean(raw.get(key)) for key in DIAGNOSTIC_FLAGS})
            record.update({key: raw.get(key) or "" for key in DIAGNOSTIC_TEXT})
            record["prediction_mean_basis"] = raw.get("prediction_mean_basis")
            record.update(configuration_id=raw["configuration_id"], sex_effect_choice=raw.get("sex_effect_choice", ""),
                          status=raw.get("status", "unknown"), converged=boolean(raw.get("converged")),
                          error=raw.get("error", ""), warnings=raw.get("warnings", ""),
                          source_table=str(path), source_row=line, terms={},
                          aic_eligible=None, aic_provisional=None, aic_comparison_available=None,
                          delta_aic_vs_null=None, source_master_path=provenance["source_master_path"],
                          source_master_sha256=provenance["source_master_sha256"])
            by_key[_key(raw, FIT_KEY)] = record
            full_fits.append({**raw, **{key: value for key, value in record.items() if key != "terms"}})
            view.append(record)
        _describe_source(provenance, list(by_key.values()))
        by_reference, reference_configs = {}, set()
        for record in by_key.values():
            if record.get("null_reference_id"):
                configuration = (record["sex_effect_choice"], record["configuration_id"])
                reference_configs.add(configuration)
                by_reference.setdefault((*configuration, record["null_reference_id"]), record)
        coef_path = folder / "coefficients.csv"
        if coef_path.is_file():
            coefs = reader.csv(coef_path, allow_blank=True, required_columns=(*FIT_KEY, "term"))
            _unique(coefs, (*FIT_KEY, "term"), f"LMM coefficient in {coef_path}")
            for line, raw in enumerate(coefs, 2):
                fit = by_key.get(_key(raw, FIT_KEY))
                if fit is None:
                    raise ValueError(f"Coefficient has no matching LMM fit: {coef_path} row {line}")
                if (raw.get("null_reference_id") or fit.get("null_reference_id")) and raw.get("null_reference_id") != fit.get("null_reference_id"):
                    raise ValueError(f"Coefficient null reference differs from its feature fit: {coef_path} row {line}")
                model_metadata = _model_metadata(raw, registry, manifest, fit=fit)
                formula_metadata = _formula_metadata(raw, registry, manifest, fit=fit)
                normalization_metadata = _normalization_metadata(raw, registry, manifest, fit=fit)
                term = raw.get("term")
                if not term:
                    raise ValueError(f"Missing coefficient term at {coef_path} row {line}")
                values = {key: number(raw.get(key)) for key in ("estimate", "std_error", "p_value", "ci_low", "ci_high")}
                if values["p_value"] is not None and not 0 <= values["p_value"] <= 1:
                    raise ValueError(f"Invalid coefficient p-value at {coef_path} row {line}")
                values["q_value"] = None
                if fit["status"] == "ok":
                    fit["terms"][term] = values
                else:
                    reader.warnings.append(f"{registry['analysis']}/{fit['roi']}: coefficient row attached to invalid fit; excluded from inference.")
                full_coefs.append({**raw, **{key: fit[key] for key in VIEW_FIELDS if key not in ("source_table", "source_row")},
                                   **model_metadata, **formula_metadata, **normalization_metadata, **values, "term": term, "fit_status": fit["status"],
                                   "source_table": str(coef_path), "source_row": line})
        else:
            reader.warnings.append(f"lmm/{registry['analysis']}: final coefficients.csv is missing.")
        aic_path = folder / "aic/comparisons.csv"
        if aic_path.is_file():
            aic_rows = reader.csv(aic_path)
            _unique([row for row in aic_rows if boolean(row.get("is_null")) is not True],
                    (*FIT_KEY, "is_null"), f"LMM AIC row in {aic_path}")
            _unique([row for row in aic_rows if boolean(row.get("is_null")) is True],
                    (*FIT_KEY, "is_null", "cohort_sha256", "null_reference_id"), f"LMM AIC null row in {aic_path}")
            for line, raw in enumerate(aic_rows, 2):
                is_null = boolean(raw.get("is_null")) is True
                fit = by_key.get(_key(raw, FIT_KEY))
                reference = fit
                if is_null:
                    configuration = (raw.get("sex_effect_choice"), raw.get("configuration_id"))
                    reference_required = raw.get("null_reference_id") or configuration in reference_configs
                    if reference_required:
                        reference = by_reference.get((*configuration, raw.get("null_reference_id")))
                        if reference is not None and raw.get("cohort_sha256") and reference["cohort_sha256"] != raw["cohort_sha256"]:
                            reference = None
                        if reference is None:
                            raise ValueError(f"AIC null reference has no matching feature fit: {aic_path} row {line}")
                    else:
                        reference = next((row for row in by_key.values()
                                          if row["sex_effect_choice"] == configuration[0]
                                          and row["configuration_id"] == configuration[1]
                                          and (not raw.get("cohort_sha256") or row["cohort_sha256"] == raw["cohort_sha256"])), None)
                model_metadata = _model_metadata(raw, registry, manifest, fit=reference, null=is_null)
                formula_metadata = _formula_metadata(raw, registry, manifest, fit=reference, null=is_null)
                normalization_metadata = _normalization_metadata(
                    raw, registry, manifest, fit=reference or configs.get(raw.get("configuration_id"), {}))
                full_aic.append({**raw, **model_metadata, **formula_metadata, **normalization_metadata,
                                 "analysis": registry["analysis"], "atlas": provenance["atlas"],
                                 "source_table": str(aic_path), "source_row": line})
                if is_null:
                    continue
                if fit is None:
                    raise ValueError(f"AIC candidate has no matching fit: {aic_path} row {line}")
                if raw.get("cohort_sha256") and fit["cohort_sha256"] and raw["cohort_sha256"] != fit["cohort_sha256"]:
                    raise ValueError(f"AIC candidate cohort differs from its feature fit: {aic_path} row {line}")
                if (raw.get("null_reference_id") or fit.get("null_reference_id")) and raw.get("null_reference_id") != fit.get("null_reference_id"):
                    raise ValueError(f"AIC candidate null reference differs from its feature fit: {aic_path} row {line}")
                for key in ("aic_eligible", "aic_provisional", "aic_comparison_available"):
                    fit[key] = boolean(raw.get(key))
                fit["delta_aic_vs_null"] = number(raw.get("delta_aic_vs_null"))
        else:
            reader.warnings.append(f"lmm/{registry['analysis']}: final aic/comparisons.csv is missing.")
        if manifest.get("planned_feature_fits") is not None and int(manifest["planned_feature_fits"]) != len(rows):
            reader.warnings.append(f"lmm/{registry['analysis']}: aggregate fit count differs from planned count.")
    return full_fits, full_coefs, full_aic, view


def _pair_sources(reader, spear, lmm):
    groups = defaultdict(list)
    for record in reader.provenance:
        groups[record["atlas"], record["roi_statistic"]].append(record)
    for key, records in groups.items():
        if len({row["kind"] for row in records}) < 2:
            continue
        hashes = {row["source_master_sha256"] for row in records}
        status = "matched" if len(hashes) == 1 and "" not in hashes else "mismatch" if "" not in hashes else "unverified"
        for row in records:
            row["source_master_match"] = status
            row["paired_analysis"] = ", ".join(other["analysis"] for other in records if other["kind"] != row["kind"])
        if status != "matched":
            reader.warnings.append(f"Source master {status} for {key[0]}/{key[1]}; analysis panels remain separate.")
    matches = {row["analysis"] for row in reader.provenance if row["kind"] == "lmm" and row["source_master_match"] == "matched"}
    metadata = defaultdict(set)
    dimensions = ("atlas", "roi_statistic", "roi", "asf", "dataset_root", "model_type_dir", "step", "threshold", "field_name")
    for row in spear:
        metadata[_key(row, dimensions)].add((row["roi_level"], row["normalization_method"], row["normalization_column"],
                                             row["normed_global_field"], row["roi_name"], row["hemi"]))
    for row in lmm:
        labels = metadata.get(_key(row, dimensions), set())
        # A matching source hash does not imply matching analysis-time field
        # transformations. Only enrich from compatible saved normalization.
        labels = {label for label in labels
                  if (row["normalization_method"] == "unknown" or row["normalization_method"] == label[1])
                  and (not row["normalization_column"] or row["normalization_column"] == label[2])
                  and (row["normed_global_field"] is None or row["normed_global_field"] == label[3])}
        labels = {(label[0], label[4], label[5]) for label in labels}
        if row["analysis"] in matches and len(labels) == 1:
            level, name, hemi = next(iter(labels))
            if row["roi_level"] == "unknown":
                row["roi_level"] = level
            row.update(roi_name=name, hemi=hemi)


def _adjust(rows, p_key, q_key, method, family_columns):
    families = defaultdict(list)
    for row in rows:
        p = number(row.get(p_key))
        row[q_key] = None
        if p is not None and row.get("fit_status", "ok") == "ok":
            families[_key(row, family_columns)].append(row)
    for family in families.values():
        family.sort(key=lambda row: row[p_key])
        size = len(family)
        factor = sum(1 / i for i in range(1, size + 1)) if method == "by" else 1
        previous = 1.0
        for index in range(size - 1, -1, -1):
            previous = min(previous, family[index][p_key] * size * factor / (index + 1))
            family[index][q_key] = previous


def _same(rows, key):
    values = {row.get(key) for row in rows}
    return next(iter(values)) if len(values) == 1 else "varies"


def _overview(spear, lmm, provenance, alpha):
    groups = defaultdict(list)
    for row in spear:
        groups[("spearman", row["analysis"], "", "", "", "", *_key(row, NORMALIZATION_FIELDS))].append(row)
    for row in lmm:
        groups[("lmm", row["analysis"], row["sex_effect_choice"], *_key(row, MODEL_DIMENSIONS),
                *_key(row, NORMALIZATION_FIELDS))].append(row)
    result = []
    for (kind, analysis, sex, *_), rows in sorted(groups.items()):
        first = rows[0]
        p = lambda row: row.get("p_value") if kind == "spearman" else row["terms"].get("E", {}).get("p_value")
        valid = lambda row: (number(row.get("rho")) is not None and p(row) is not None) if kind == "spearman" else row["status"] == "ok"
        source = next(item for item in provenance if item["kind"] == kind and item["analysis"] == analysis)
        result.append({"kind": kind, "analysis": analysis, "atlas": first["atlas"], "roi_statistic": first["roi_statistic"],
                       **{key: first.get(key, "") for key in MODEL_FIELDS},
                       **{key: first.get(key, "") for key in FORMULA_FIELDS},
                       **{key: first.get(key) for key in NORMALIZATION_FIELDS},
                       "sex_effect_choice": sex, "n_results": len(rows), "n_valid": sum(valid(r) for r in rows),
                       "significance_term": "rho" if kind == "spearman" else "E",
                       "n_failed": sum(not valid(r) for r in rows),
                       **(_inference_diagnostics(rows) if kind == "lmm" else
                          {name: None for name in ("n_converged_without_wald", "n_not_converged", "n_convergence_unknown")}),
                       "n_significant": sum(valid(r) and p(r) is not None and p(r) <= alpha for r in rows),
                       "n_interaction_significant": sum(r["status"] == "ok" and r["terms"].get("E:ef_sf", {}).get("p_value") is not None
                                                         and r["terms"]["E:ef_sf"]["p_value"] <= alpha for r in rows) if kind == "lmm" else None,
                       "n_permutation_significant": sum(r.get("p_permutation") is not None and r["p_permutation"] <= alpha for r in rows) if kind == "spearman" else None,
                       "n_people": _same(rows, "n_people"), "n": _same(rows, "n"),
                       "source_master_match": source["source_master_match"],
                       "aic_provisional_count": sum(r.get("aic_provisional") is True for r in rows),
                       "significance_definition": "ordinary Spearman p_value" if kind == "spearman" else "E coefficient p_value (interaction counted separately)"})
    return result


def _stability(spear, lmm, alpha):
    dimensions = ("atlas", "roi_level", "roi", "field_name", "outcome", "asf", *NORMALIZATION_FIELDS, "dataset_root", *MODEL_DIMENSIONS, "full_formula", "null_formula")
    groups = defaultdict(list)
    for row in spear:
        groups[("spearman", *(_key(row, dimensions)), row["value_type"], "", "rho")].append((row, row["rho"], row["p_value"]))
    terms = defaultdict(set)
    for row in lmm:
        terms[row["analysis"]].update(row["terms"])
    for row in lmm:
        for term in sorted(terms[row["analysis"]]):
            coefficient = row["terms"].get(term, {})
            groups[("lmm", *(_key(row, dimensions)), "", row["sex_effect_choice"], term)].append(
                (row, coefficient.get("estimate"), coefficient.get("p_value")))
    result = []
    for key, items in sorted(groups.items()):
        effects = [effect for _, effect, p in items if effect is not None and p is not None]
        positive = sum(value > 0 for value in effects)
        negative = sum(value < 0 for value in effects)
        result.append({**dict(zip(("kind", *dimensions, "value_type", "sex_effect_choice", "term"), key)),
                       "normed_global_field": items[0][0].get("normed_global_field"),
                       "formula_name": _same([row for row, _, _ in items], "formula_name") or "",
                       "n_configurations": len(items), "n_statistics": len({r["roi_statistic"] for r, _, _ in items}),
                       "n_valid": len(effects), "n_unavailable": len(items) - len(effects),
                       "n_significant": sum(p is not None and effect is not None and p <= alpha for _, effect, p in items),
                       "n_positive": positive, "n_negative": negative,
                       "sign_consistency": max(positive, negative) / len(effects) if effects else None,
                       "effect_min": min(effects) if effects else None, "effect_max": max(effects) if effects else None,
                       "effect_median": median(effects) if effects else None})
    return result


def _run_roots(value, kind):
    """Resolve one saved run or an ordered sequence without counting aliases twice."""
    if value is None or isinstance(value, str) and not value:
        return []
    if isinstance(value, (str, PathLike)):
        values = [value]
    elif isinstance(value, Sequence):
        values = list(value)
    else:
        raise ValueError(f"{kind} run must be a path or a sequence of paths.")
    roots, seen = [], set()
    for item in values:
        if not isinstance(item, (str, PathLike)) or isinstance(item, str) and not item:
            raise ValueError(f"{kind} run must contain nonempty paths.")
        root = Path(item).expanduser().resolve()
        if root in seen:
            raise ValueError(f"Duplicate {kind} run directory: {root}")
        seen.add(root)
        roots.append(root)
    return roots


def build_report(spearman_run, lmm_run, output_dir, alpha=.05, fdr_method="none", title="Analysis review",
                 pdf=False, pdf_terms=("E", "E:ef_sf")):
    """Review one or more saved runs per kind in one fresh HTML/CSV report.

    Runs are combined before source pairing, duplicate-hypothesis checks, and
    FDR adjustment. Analysis names must be unique across runs of the same kind.
    """
    spear_roots = _run_roots(spearman_run, "spearman")
    lmm_roots = _run_roots(lmm_run, "lmm")
    if not spear_roots and not lmm_roots:
        raise ValueError("Supply at least one Spearman or LMM run.")
    if not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or not 0 < alpha <= 1:
        raise ValueError("alpha must satisfy 0 < alpha <= 1.")
    if fdr_method not in ("none", "bh", "by"):
        raise ValueError("fdr_method must be none, bh, or by.")
    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Report output already exists; choose a fresh directory: {output}")
    if pdf:
        if isinstance(pdf_terms, str) or not pdf_terms or any(not isinstance(term, str) or not term.strip() for term in pdf_terms):
            raise ValueError("pdf_terms must be a nonempty sequence of coefficient term names.")
        pdf_terms = list(dict.fromkeys(pdf_terms))
        if importlib.util.find_spec("matplotlib") is None:
            raise ImportError("--pdf requires matplotlib. Activate simnibs_env and run with its Python, or omit --pdf for HTML/CSV only.")
    reader = _Reader()
    full_spear, spear = [], []
    for root in spear_roots:
        loaded_full, loaded_view = _load_spearman(reader, root)
        full_spear.extend(loaded_full)
        spear.extend(loaded_view)
    full_fits, coefs, aic, lmm = [], [], [], []
    for root in lmm_roots:
        loaded_fits, loaded_coefs, loaded_aic, loaded_view = _load_lmm(reader, root)
        full_fits.extend(loaded_fits)
        coefs.extend(loaded_coefs)
        aic.extend(loaded_aic)
        lmm.extend(loaded_view)
    if not spear and not lmm:
        raise ValueError("No final aggregate result rows were found in the supplied runs.")
    # A copied/aliased analysis must not silently double-count tests or FDR families.
    for rows, columns, label in (
        (full_spear, ("atlas", "roi_level", "roi_statistic", "roi", *CONFIG, "outcome", "value_type"), "cross-analysis Spearman hypothesis"),
        (full_fits, ("atlas", "roi_level", "roi_statistic", "roi", *CONFIG, "outcome", "sex_effect_choice", "model_id", *MODEL_DIMENSIONS), "cross-analysis LMM fit"),
    ):
        identities = ({**row, "source_identity": row.get("source_master_sha256") or row.get("source_master_path") or row["analysis"]} for row in rows)
        _unique(identities, ("source_identity", *columns), label)
    _pair_sources(reader, spear, lmm)
    if fdr_method != "none":
        for p, q in (("p_value", "q_value"), ("p_permutation", "q_permutation")):
            _adjust(spear, p, q, fdr_method, ("outcome", "field_name"))
        _adjust(coefs, "p_value", "q_value", fdr_method, ("outcome", "field_name", "term"))
        for row, compact in zip(full_spear, spear):
            row.update(q_value=compact["q_value"], q_permutation=compact["q_permutation"])
        lookup = {(row["analysis"], *_key(row, FIT_KEY), row["term"]): row["q_value"] for row in coefs}
        for raw, fit in zip(full_fits, lmm):
            for term, coefficient in fit["terms"].items():
                coefficient["q_value"] = lookup.get((fit["analysis"], *_key(raw, FIT_KEY), term))
    enriched = {}
    for raw, fit in zip(full_fits, lmm):
        raw.update({key: fit.get(key) for key in ("roi_level", "roi_name", *NORMALIZATION_FIELDS, "aic_eligible", "aic_provisional", "aic_comparison_available", "delta_aic_vs_null")})
        enriched[(raw["analysis"], *_key(raw, FIT_KEY))] = fit
    for row in coefs:
        fit = enriched[(row["analysis"], *_key(row, FIT_KEY))]
        row.update({key: fit[key] for key in ("roi_level", "roi_name", *NORMALIZATION_FIELDS, "hemi")})
    failed = sum(row["status"] != "ok" for row in lmm)
    inference_diagnostics = _inference_diagnostics(lmm)
    reason_groups = defaultdict(int)
    for row in lmm:
        if row["status"] != "ok":
            reason_groups[_key(row, ("link_function", "sex_effect_choice", "error_type", "error"))] += 1
    inference_failure_reasons = [{**dict(zip(("link_function", "sex_effect_choice", "error_type", "error"), key)), "n_fits": value}
                                 for key, value in sorted(reason_groups.items())]
    if failed:
        reader.warnings.append(
            f"{failed:,} regression fits lack valid coefficient inference: "
            f"{inference_diagnostics['n_converged_without_wald']:,} converged, "
            f"{inference_diagnostics['n_not_converged']:,} did not converge, "
            f"{inference_diagnostics['n_convergence_unknown']:,} have unknown convergence. "
            "Convergence alone does not establish valid Wald inference.")
        for reason in inference_failure_reasons:
            diagnostic = ": ".join(value for value in (reason["error_type"], reason["error"]) if value) or "Saved reason unavailable"
            reader.warnings.append(f"Unavailable Wald inference ({reason['link_function']}, sex={reason['sex_effect_choice']}): {reason['n_fits']:,} fits; {diagnostic}")
    provisional = sum(row["aic_provisional"] is True for row in lmm)
    if provisional:
        reader.warnings.append(f"{provisional:,} ROI AIC comparisons are provisional; AIC eligibility is separate from coefficient-inference validity.")
    outside_bounds = sum((row.get("prediction_outside_bounds_count") or 0) > 0 for row in lmm)
    if outside_bounds:
        reader.warnings.append(f"{outside_bounds:,} regression fits have predicted means outside baseline-specific CGI-change bounds; coefficient-inference validity is recorded separately.")
    reader.warnings = list(dict.fromkeys(reader.warnings))
    overview = _overview(spear, lmm, reader.provenance, alpha)
    stability = _stability(spear, lmm, alpha)
    generated = datetime.now(ZoneInfo("America/Chicago")).isoformat()
    summary = {"title": title, "generated_at": generated, "alpha": alpha, "fdr_method": fdr_method,
               "fdr_description": FDR_DESCRIPTION, "warnings": reader.warnings,
               "inference_diagnostics": inference_diagnostics, "inference_failure_reasons": inference_failure_reasons,
               "pdf_enabled": bool(pdf), "pdf_terms": list(pdf_terms) if pdf else [],
               "spearman_run": "; ".join(map(str, spear_roots)) or None,
               "lmm_run": "; ".join(map(str, lmm_roots)) or None,
               "spearman_runs": list(map(str, spear_roots)), "lmm_runs": list(map(str, lmm_roots))}
    # Keep browser data compact; full original metadata is retained in CSV exports.
    compact_spear = [{key: row.get(key) for key in (*VIEW_FIELDS, "value_type", "status", "reason", "rho", "r_squared", "p_value", "p_permutation", "q_value", "q_permutation")} for row in spear]
    compact_lmm = [{key: row.get(key) for key in (*VIEW_FIELDS, *MODEL_FIELDS, *FORMULA_FIELDS, "model_id", *PREDICTION_NUMBERS, *PREDICTION_FLAGS, *DIAGNOSTIC_NUMBERS, *DIAGNOSTIC_FLAGS, *DIAGNOSTIC_TEXT, "prediction_mean_basis", "sex_effect_choice", "status", "converged", "error", "warnings",
                                                "aic_eligible", "aic_provisional", "aic_comparison_available", "delta_aic_vs_null", "terms")} for row in lmm]
    payload = {"summary": summary, "overview": overview, "provenance": reader.provenance, "spearman": compact_spear, "lmm": compact_lmm}
    template_path = Path(__file__).with_name("report_template.html")
    template = template_path.read_text(encoding="utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    for name, rows in (("spearman", full_spear), ("lmm_fits", full_fits), ("lmm_coefficients", coefs), ("lmm_aic", aic),
                       ("overview", overview), ("roi_stability", stability), ("provenance", reader.provenance)):
        _write_csv(output / f"{name}.csv", rows)
    _write_html(output / "index.html", template, title, payload)
    pdf_info = None
    if pdf:
        from .analysis_report_pdf import write_pdf
        pdf_info = write_pdf(payload, output / "report.pdf", terms=pdf_terms)
    # Detect saved-result changes during collection rather than silently mixing versions.
    changed = [path for path, source in reader.sources.items() if _hash(Path(path)) != source["sha256"]]
    if changed:
        raise ValueError("Input result files changed during reporting: " + ", ".join(changed))
    manifest = {"schema_version": 1, **summary, "output_directory": str(output),
                "counts": {"spearman_rows": len(spear), "lmm_fit_rows": len(lmm), "lmm_coefficient_rows": len(coefs),
                           "lmm_aic_rows": len(aic), "overview_rows": len(overview)},
                "fdr_family_definition": FDR_DESCRIPTION, "inputs": list(reader.sources.values()),
                "master_provenance": reader.provenance,
                "pdf": pdf_info,
                "report_code_sha256": {str(path): _hash(path) for path in (Path(__file__), template_path)},
                "artifacts": {path.name: {"sha256": _hash(path), "bytes": path.stat().st_size} for path in sorted(output.iterdir())}}
    if pdf:
        renderer = Path(__file__).with_name("analysis_report_pdf.py")
        manifest["report_code_sha256"][str(renderer)] = _hash(renderer)
    with (output / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    return manifest
