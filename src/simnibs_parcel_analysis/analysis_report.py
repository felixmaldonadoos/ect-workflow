"""Read-only review of saved, atlas-agnostic correlation and regression results.

Only final aggregate tables are read. No clinical masters or numerical fitting
modules are imported. The generated HTML works offline using its embedded data.
"""

from __future__ import annotations

from collections import defaultdict
import csv
from datetime import datetime
from hashlib import sha256
import html
import importlib.util
import json
import math
from pathlib import Path
import re
from statistics import median
from zoneinfo import ZoneInfo


CONFIG = ("asf", "dataset_root", "normalization_method", "normalization_column", "model_type_dir", "step", "threshold", "field_name")
FIT_KEY = ("configuration_id", "sex_effect_choice", "feature_id", "model_id")
VIEW_FIELDS = ("analysis", "atlas", "roi_level", "roi_statistic", "roi", "roi_name", "hemi",
               *CONFIG, "outcome", "n", "n_people", "source_table", "source_row")
FDR_DESCRIPTION = (
    "Spearman: one family per outcome and field across all included masters, configurations, "
    "and raw/scaled values; ordinary and permutation p-values adjusted separately. "
    "Regression: one family per outcome, field, and coefficient term across all included "
    "masters, configurations, and sex models with available valid inference. "
    "Families are fixed before browser filtering; unavailable p-values are not imputed."
)


def number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def boolean(value):
    if value is True or str(value).lower() in ("true", "1", "yes"):
        return True
    if value is False or str(value).lower() in ("false", "0", "no"):
        return False
    return None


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


class _Reader:
    def __init__(self):
        self.sources = {}
        self.warnings = []
        self.provenance = []

    def _record(self, path):
        path = path.resolve()
        self.sources[str(path)] = {"path": str(path), "sha256": _hash(path), "bytes": path.stat().st_size}

    def json(self, path):
        self._record(path)
        with path.open(encoding="utf-8") as stream:
            return json.load(stream)

    def csv(self, path, delimiter=","):
        self._record(path)
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream, delimiter=delimiter)
            if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
                raise ValueError(f"Missing or duplicate CSV columns: {path}")
            rows = list(reader)
        if any(None in row for row in rows):
            raise ValueError(f"Malformed CSV record: {path}")
        return rows

    def analyses(self, root, kind):
        marker = "spearman.csv" if kind == "spearman" else "fit_status.csv"
        if not root.is_dir():
            raise ValueError(f"{kind} run directory does not exist: {root}")
        registry = root / "masters.tsv"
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
            return [(base / row["analysis"], row) for row in rows]
        base = root / "lmm" if kind == "lmm" and (root / "lmm").is_dir() else root
        folders = [base] if (base / marker).is_file() else sorted(p.parent for p in base.glob(f"*/{marker}"))
        return [(folder, {"analysis": folder.name}) for folder in folders]

    def provenance_row(self, kind, folder, registry, manifest, status):
        source = manifest.get("inputs", {}).get("master_path", {}) if kind == "lmm" else {}
        record = {
            "kind": kind, "analysis": registry["analysis"], "atlas": registry.get("atlas", ""),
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
    atlas = registry.get("atlas") or raw.get("atlas") or raw.get("feature_atlas")
    if not atlas:
        suffix = "_" + statistic
        atlas = analysis[:-len(suffix)] if analysis.endswith(suffix) else analysis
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
    formula = raw.get("full_formula") or raw.get("formula") or raw.get("fixed_formula") or manifest.get("arguments", {}).get("formula")
    outcome = (formula.split("~", 1)[0].strip() if formula and "~" in formula else None) if kind == "lmm" else None
    result.update(analysis=analysis, atlas=atlas, roi_statistic=statistic, roi=roi,
                  roi_level=raw.get("roi_level") or raw.get("feature_roi_level") or "unknown",
                  roi_name=raw.get("feature_roi_name") or raw.get("roi_name") or roi,
                  hemi=raw.get("feature_hemi") or ("LH" if roi.startswith("lh.") else "RH" if roi.startswith("rh.") else ""),
                  normalization_method=raw.get("normalization_method") or "unknown",
                  outcome=raw.get("y") or outcome or manifest.get("settings", {}).get("outcome") or manifest.get("outcome") or "unknown",
                  n=number(raw.get("n", raw.get("n_series"))), n_people=number(raw.get("n_people")))
    return result


def _describe_source(provenance, rows):
    for column in ("atlas", "roi_statistic"):
        values = {row[column] for row in rows}
        if len(values) > 1:
            raise ValueError(f"Multiple {column} values in one saved analysis: {provenance['analysis']}")
        if values:
            provenance[column] = next(iter(values))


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
            record.update(value_type=raw.get("value_type") or "raw", source_table=str(path), source_row=line)
            for key in ("rho", "p_value", "p_permutation"):
                record[key] = number(raw.get(key))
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
            context = {**configs.get(raw["configuration_id"], {}), **raw}
            record = _canonical(context, registry, manifest, "lmm")
            record.update(sex_effect_choice=raw.get("sex_effect_choice", ""), fit_backend=raw.get("fit_backend", "unknown"),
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
        coef_path = folder / "coefficients.csv"
        if coef_path.is_file():
            coefs = reader.csv(coef_path)
            _unique(coefs, (*FIT_KEY, "term"), f"LMM coefficient in {coef_path}")
            for line, raw in enumerate(coefs, 2):
                fit = by_key.get(_key(raw, FIT_KEY))
                if fit is None:
                    raise ValueError(f"Coefficient has no matching LMM fit: {coef_path} row {line}")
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
                                   **values, "term": term, "fit_status": fit["status"],
                                   "source_table": str(coef_path), "source_row": line})
        else:
            reader.warnings.append(f"lmm/{registry['analysis']}: final coefficients.csv is missing.")
        aic_path = folder / "aic/comparisons.csv"
        if aic_path.is_file():
            aic_rows = reader.csv(aic_path)
            _unique(aic_rows, (*FIT_KEY, "is_null"), f"LMM AIC row in {aic_path}")
            for line, raw in enumerate(aic_rows, 2):
                full_aic.append({**raw, "analysis": registry["analysis"], "atlas": provenance["atlas"],
                                 "source_table": str(aic_path), "source_row": line})
                if boolean(raw.get("is_null")) is True:
                    continue
                fit = by_key.get(_key(raw, FIT_KEY))
                if fit is None:
                    raise ValueError(f"AIC candidate has no matching fit: {aic_path} row {line}")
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
        metadata[_key(row, dimensions)].add((row["roi_level"], row["normalization_method"], row["normalization_column"], row["roi_name"], row["hemi"]))
    for row in lmm:
        labels = metadata.get(_key(row, dimensions), set())
        if row["analysis"] in matches and len(labels) == 1:
            level, normalization, normalization_column, name, hemi = next(iter(labels))
            if row["roi_level"] == "unknown":
                row["roi_level"] = level
            if row["normalization_method"] == "unknown":
                row["normalization_method"] = normalization
                row["normalization_column"] = normalization_column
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
        groups["spearman", row["analysis"], ""].append(row)
    for row in lmm:
        groups["lmm", row["analysis"], row["sex_effect_choice"]].append(row)
    result = []
    for (kind, analysis, sex), rows in sorted(groups.items()):
        first = rows[0]
        p = lambda row: row.get("p_value") if kind == "spearman" else row["terms"].get("E", {}).get("p_value")
        valid = lambda row: (number(row.get("rho")) is not None and p(row) is not None) if kind == "spearman" else row["status"] == "ok"
        source = next(item for item in provenance if item["kind"] == kind and item["analysis"] == analysis)
        result.append({"kind": kind, "analysis": analysis, "atlas": first["atlas"], "roi_statistic": first["roi_statistic"],
                       "sex_effect_choice": sex, "n_results": len(rows), "n_valid": sum(valid(r) for r in rows),
                       "significance_term": "rho" if kind == "spearman" else "E",
                       "n_failed": sum(not valid(r) for r in rows),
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
    dimensions = ("atlas", "roi_level", "roi", "field_name", "outcome", "asf", "normalization_method", "normalization_column", "dataset_root")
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
                       "n_configurations": len(items), "n_statistics": len({r["roi_statistic"] for r, _, _ in items}),
                       "n_valid": len(effects), "n_unavailable": len(items) - len(effects),
                       "n_significant": sum(p is not None and effect is not None and p <= alpha for _, effect, p in items),
                       "n_positive": positive, "n_negative": negative,
                       "sign_consistency": max(positive, negative) / len(effects) if effects else None,
                       "effect_min": min(effects) if effects else None, "effect_max": max(effects) if effects else None,
                       "effect_median": median(effects) if effects else None})
    return result


def build_report(spearman_run, lmm_run, output_dir, alpha=.05, fdr_method="none", title="Analysis review",
                 pdf=False, pdf_terms=("E", "E:ef_sf")):
    """Generate a new report directory and return its provenance manifest."""
    if not spearman_run and not lmm_run:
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
    spear_root = Path(spearman_run).expanduser().resolve() if spearman_run else None
    lmm_root = Path(lmm_run).expanduser().resolve() if lmm_run else None
    reader = _Reader()
    full_spear, spear = _load_spearman(reader, spear_root) if spear_root else ([], [])
    full_fits, coefs, aic, lmm = _load_lmm(reader, lmm_root) if lmm_root else ([], [], [], [])
    if not spear and not lmm:
        raise ValueError("No final aggregate result rows were found in the supplied runs.")
    # A copied/aliased analysis must not silently double-count tests or FDR families.
    for rows, columns, label in (
        (full_spear, ("atlas", "roi_level", "roi_statistic", "roi", *CONFIG, "outcome", "value_type"), "cross-analysis Spearman hypothesis"),
        (full_fits, ("atlas", "roi_level", "roi_statistic", "roi", *CONFIG, "outcome", "sex_effect_choice", "model_id"), "cross-analysis LMM fit"),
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
        raw.update({key: fit.get(key) for key in ("roi_level", "roi_name", "normalization_method", "normalization_column", "aic_eligible", "aic_provisional", "aic_comparison_available", "delta_aic_vs_null")})
        enriched[(raw["analysis"], *_key(raw, FIT_KEY))] = fit
    for row in coefs:
        fit = enriched[(row["analysis"], *_key(row, FIT_KEY))]
        row.update({key: fit[key] for key in ("roi_level", "roi_name", "normalization_method", "normalization_column", "hemi")})
    failed = sum(row["status"] != "ok" for row in lmm)
    if failed:
        reader.warnings.append(f"{failed:,} regression fits lack valid coefficient inference. Convergence alone is not a validity filter.")
    provisional = sum(row["aic_provisional"] is True for row in lmm)
    if provisional:
        reader.warnings.append(f"{provisional:,} ROI AIC comparisons are provisional; AIC eligibility is separate from coefficient-inference validity.")
    reader.warnings = list(dict.fromkeys(reader.warnings))
    overview = _overview(spear, lmm, reader.provenance, alpha)
    stability = _stability(spear, lmm, alpha)
    generated = datetime.now(ZoneInfo("America/Chicago")).isoformat()
    summary = {"title": title, "generated_at": generated, "alpha": alpha, "fdr_method": fdr_method,
               "fdr_description": FDR_DESCRIPTION, "warnings": reader.warnings,
               "pdf_enabled": bool(pdf), "pdf_terms": list(pdf_terms) if pdf else [],
               "spearman_run": str(spear_root) if spear_root else None, "lmm_run": str(lmm_root) if lmm_root else None}
    # Keep browser data compact; full original metadata is retained in CSV exports.
    compact_spear = [{key: row.get(key) for key in (*VIEW_FIELDS, "value_type", "rho", "p_value", "p_permutation", "q_value", "q_permutation")} for row in spear]
    compact_lmm = [{key: row.get(key) for key in (*VIEW_FIELDS, "sex_effect_choice", "fit_backend", "status", "converged", "error", "warnings",
                                                "aic_eligible", "aic_provisional", "aic_comparison_available", "delta_aic_vs_null", "terms")} for row in lmm]
    payload = {"summary": summary, "overview": overview, "provenance": reader.provenance, "spearman": compact_spear, "lmm": compact_lmm}
    template_path = Path(__file__).with_name("report_template.html")
    template = template_path.read_text(encoding="utf-8")
    if "__REPORT_DATA__" not in template or "__REPORT_TITLE__" not in template:
        raise ValueError("Report HTML template is missing its data/title placeholders.")
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    encoded = encoded.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    rendered = template.replace("__REPORT_TITLE__", html.escape(title, quote=True)).replace("__REPORT_DATA__", encoded)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    for name, rows in (("spearman", full_spear), ("lmm_fits", full_fits), ("lmm_coefficients", coefs), ("lmm_aic", aic),
                       ("overview", overview), ("roi_stability", stability), ("provenance", reader.provenance)):
        _write_csv(output / f"{name}.csv", rows)
    (output / "index.html").write_text(rendered, encoding="utf-8")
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
