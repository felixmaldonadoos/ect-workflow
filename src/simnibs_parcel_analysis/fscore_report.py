"""Validate finalized F-test aggregates and build a pooled-BH offline report."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from datetime import datetime
from hashlib import sha256
import html
import json
import math
from pathlib import Path
import re
from zoneinfo import ZoneInfo

BLOCKS = ("efield", "dosage", "electrode_placement")
AGES = ("standard", "binned")
FAMILIES = ("standard", "cabnp")
CONTEXT = ("asf", "dataset_root", "model_type_dir", "step", "threshold", "field_name")
NORMALIZATION = ("normalization_method", "normalization_column", "normed_global_field")
COUNTS = ("n_observations", "n_people", "n_input", "n_missing", "n_dropped")
NUMBERS = (*COUNTS, "comparison_n_observations", "comparison_full_rank", "comparison_null_rank",
           "comparison_full_rss", "comparison_null_rss", "comparison_f_statistic", "comparison_f_p_value",
           "comparison_f_df_num", "comparison_f_df_den", "comparison_partial_r_squared", "comparison_cohens_f_squared")
DISPLAY = ("comparison_block", "comparison_age_view", "atlas", "roi_statistic", "global_field_normalization",
           "feature_id", "roi_name", *CONTEXT, "comparison_available",
           "comparison_f_statistic", "comparison_f_p_value", "comparison_q_value", "comparison_f_df_num",
           "comparison_f_df_den", "comparison_partial_r_squared", "comparison_cohens_f_squared", *COUNTS, "comparison_reason",
           "analysis", "configuration_id", "cohort_id", "cohort_sha256", "null_reference_id",
           "comparison_full_formula", "comparison_null_formula", "comparison_status", "source_table", "source_row")
DISPLAY += ("full_fit_status", "full_fit_error", "null_fit_status", "null_fit_error")
FDR_DESCRIPTION = ("One pooled Benjamini-Hochberg family across all four contrasts, both age views, "
                   "all included atlases, ROI statistics, configurations and field normalizations. "
                   "Unavailable tests remain visible but are excluded from adjustment. "
                   "Adjusted p-values are fixed before browser filtering.")
CAVEATS = [
    "F tests assess added terms conditional on retained terms. F has no effect direction and does not establish causality.",
    "E-field and dosage blocks both include E:ef_sf. Their contributions overlap; partial R-squared values cannot be added.",
    "Configurations, ROI statistics, normalizations and age views reuse observations; agreement is sensitivity evidence, not independent replication.",
    "Classical F calibration assumes independent courses. The source cohort has 35 courses from 26 people; repeated-person dependence is not adjusted.",
    "Placement is imbalanced in the source cohort: 32 BL versus 3 RUL courses from only 2 people; all RUL courses are female. ROI subsets can have still fewer observations or no placement contrast.",
]


def _hash(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class _Reader:
    def __init__(self):
        self.sources = {}

    def record(self, path):
        path = Path(path).resolve(strict=True)
        self.sources[str(path)] = dict(path=str(path), sha256=_hash(path), bytes=path.stat().st_size)
        return path

    def json(self, path):
        with self.record(path).open(encoding="utf-8") as stream:
            return json.load(stream)

    def csv(self, path, required=(), delimiter=","):
        with self.record(path).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, delimiter=delimiter)
            names = reader.fieldnames
            if not names or len(names) != len(set(names)) or any(not name.strip() for name in names):
                raise ValueError(f"Missing or duplicate CSV columns: {path}")
            if set(required) - set(names):
                raise ValueError(f"Missing required columns {sorted(set(required)-set(names))}: {path}")
            rows = list(reader)
        if any(None in row or None in row.values() for row in rows):
            raise ValueError(f"Malformed CSV rows: {path}")
        return rows

    def unchanged(self):
        if any(_hash(path) != item["sha256"] for path, item in self.sources.items()):
            raise ValueError("Saved inputs changed during reporting")


def _path(value, parent):
    result = Path(value).expanduser()
    return (result if result.is_absolute() else parent / result).resolve()


def _number(value, field):
    if value is None or str(value) in ("", "NaN", "nan"):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Non-numeric {field}") from error
    if not math.isfinite(value):
        raise ValueError(f"Non-finite {field}")
    return value


def _text(value):
    return "" if value is None or str(value) in ("", "NaN", "nan") else str(value)


def _same_saved(first, second):
    if isinstance(second, bool):
        return _text(first).lower() in (("true","1","1.0") if second else ("false","0","0.0"))
    if isinstance(second, (int,float)):
        return _number(first, "saved context") == second
    return _text(first) == _text(second)


def _count(value, field):
    value = _number(value, field)
    if value is None or value < 0 or value != int(value):
        raise ValueError(f"Expected nonnegative integer {field}")
    return int(value)


def _name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError(f"Unsafe analysis name: {value!r}")
    return value


def _contrasts(block):
    return [block, "interaction"] if block == "efield" else [block]


def _experiments(reader, root):
    rows = reader.csv(root / "experiments.tsv", ("block", "age_view", "master_family", "results_root", "job_id"), "\t")
    expected = {(b, a, f) for b in BLOCKS for a in AGES for f in FAMILIES}
    seen, paths = set(), set()
    for row in rows:
        identity = tuple(row[k] for k in ("block", "age_view", "master_family"))
        if identity not in expected or identity in seen:
            raise ValueError(f"Unexpected or duplicate experiment: {identity}")
        seen.add(identity)
        if not row["results_root"] or not row["job_id"]:
            raise ValueError(f"Incomplete experiment receipt: {identity}")
        parent = _path(row["results_root"], root)
        if parent in paths:
            raise ValueError(f"Duplicate experiment source directory: {parent}")
        paths.add(parent)
        matches = sorted(parent.glob("lmm_*/analyses.tsv")) if parent.is_dir() else []
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one LMM batch under {parent}; found {len(matches)}")
        row["batch_directory"] = matches[0].parent.resolve()
    if seen != expected:
        raise ValueError(f"Missing required experiment families: {sorted(expected-seen)}")
    return rows


def _analyses(reader, experiment):
    root = experiment["batch_directory"]
    masters = reader.csv(root / "masters.tsv", ("analysis", "atlas", "roi_statistic", "master_path"), "\t")
    if not masters:
        raise ValueError(f"Empty source-master registry: {root}")
    if (root / "input_masters.tsv").is_file():
        reader.record(root / "input_masters.tsv")
    pairs, paths, names = set(), set(), set()
    for master in masters:
        name = _name(master["analysis"])
        pair = (master["atlas"], master["roi_statistic"])
        path = _path(master["master_path"], root)
        if (not all(master[k] for k in ("atlas", "roi_statistic", "master_path"))
                or pair in pairs or path in paths or name in names):
            raise ValueError(f"Duplicate or incomplete source master: {root}")
        pairs.add(pair)
        paths.add(path)
        names.add(name)
    rows = reader.csv(root / "analyses.tsv", ("analysis", "atlas", "roi_statistic", "master_path",
                      "global_field_normalization", "link_function", "comparison_block", "comparison_age_view"), "\t")
    modes = {row["global_field_normalization"] for row in rows}
    if not modes or modes - {"raw", "normalized"}:
        raise ValueError(f"F-test analyses require explicit raw/normalized fields: {root}")
    suffix = f"_fscore_{experiment['block']}_{experiment['age_view']}"
    expected = {f"{m['analysis']}_{mode}{suffix}": (m, mode) for m in masters for mode in modes}
    seen = set()
    for row in rows:
        name = _name(row["analysis"])
        if name not in expected or name in seen:
            raise ValueError(f"Unexpected or duplicate F-test analysis: {name}")
        seen.add(name)
        master, mode = expected[name]
        if (row["comparison_block"] != experiment["block"] or row["comparison_age_view"] != experiment["age_view"]
                or row["link_function"] != "identity" or row["global_field_normalization"] != mode
                or any(row[k] != master[k] for k in ("atlas", "roi_statistic"))
                or _path(row["master_path"], root) != _path(master["master_path"], root)):
            raise ValueError(f"F-test registry disagrees with frozen experiment: {name}")
    if seen != set(expected):
        raise ValueError(f"Missing expected F-test analyses: {sorted(set(expected)-seen)}")
    return rows, (pairs, modes)


def _load_analysis(reader, experiment, registry):
    folder = experiment["batch_directory"] / "lmm" / registry["analysis"]
    run, summary = reader.json(folder / "run.json"), reader.json(folder / "summary.json")
    blocks = _contrasts(experiment["block"])
    for metadata in (run, summary):
        if (metadata.get("comparison_block") != experiment["block"]
                or metadata.get("comparison_age_view") != experiment["age_view"] or metadata.get("f_test_blocks") != blocks):
            raise ValueError(f"Frozen F-test contrast/age metadata disagrees: {folder}")
        if metadata.get("comparison_settings",{}).get("method") != "partial_f":
            raise ValueError(f"Frozen comparison method is not partial_f: {folder}")
    if summary.get("status") != "complete":
        raise ValueError(f"F-test analysis has not completed: {folder}")
    if (run.get("analysis_name") != registry["analysis"] or run.get("link_function") != "identity"
            or run.get("sex_effects") != ["fixed"]):
        raise ValueError(f"F-score report requires the registered fixed-sex identity analysis: {folder}")
    if any(run.get(k) != registry[k] for k in ("atlas", "roi_statistic")):
        raise ValueError(f"Frozen atlas/statistic disagrees with registry: {folder}")
    if run.get("global_field_normalization") != registry["global_field_normalization"]:
        raise ValueError(f"Frozen global normalization disagrees with registry: {folder}")
    features, configurations = run.get("features"), run.get("configurations")
    if not isinstance(features, dict) or not features or not isinstance(configurations, list) or not configurations:
        raise ValueError(f"Missing frozen ROI/configuration plan: {folder}")
    config_ids = [item.get("configuration_id") for item in configurations]
    configs = {item.get("configuration_id"):item for item in configurations}
    if not all(config_ids) or len(set(config_ids)) != len(config_ids):
        raise ValueError(f"Duplicate frozen configuration IDs: {folder}")
    configuration_hashes = {key: item.get("sha256") for key, item in configs.items()}
    if any(not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
           for digest in configuration_hashes.values()):
        raise ValueError(f"Missing or invalid frozen configuration hash: {folder}")
    expected = {(str(f), str(c), b) for f in features for c in config_ids for b in blocks}
    for metadata in (run, summary):
        if _count(metadata.get("planned_f_tests"), "planned_f_tests") != len(expected):
            raise ValueError(f"Planned F-test count disagrees with frozen grid: {folder}")
    if _count(run.get("planned_feature_fits"), "planned_feature_fits") != len(features)*len(configurations):
        raise ValueError(f"Frozen fit count disagrees with ROI/configuration grid: {folder}")
    source = run.get("inputs", {}).get("master_path", {})
    if (not source.get("path") or not source.get("sha256")
            or _path(source["path"], folder) != _path(registry["master_path"], experiment["batch_directory"])):
        raise ValueError(f"Frozen source provenance disagrees with registry: {folder}")
    table = folder / "f_tests.csv"
    required = ("analysis", "feature_id", "configuration_id", "comparison_block", "comparison_age_view", "atlas",
                "roi_statistic", *NORMALIZATION, "cohort_id", "cohort_sha256", "null_reference_id",
                "comparison_status", "comparison_method", "comparison_relation", "comparison_reason",
                "comparison_full_model_id", "comparison_null_model_id", "comparison_full_formula", "comparison_null_formula",
                "comparison_requested_method",
                "comparison_f_statistic", "comparison_f_p_value", "comparison_f_df_num", "comparison_f_df_den",
                "comparison_full_rank", "comparison_null_rank", "comparison_full_rss", "comparison_null_rss", "comparison_n_observations",
                "comparison_partial_r_squared", *COUNTS)
    rows = reader.csv(table, required)
    saved_hash = summary.get("artifacts_sha256", {}).get("f_tests.csv")
    if not saved_hash or saved_hash != reader.sources[str(table.resolve())]["sha256"]:
        raise ValueError(f"Final F-test aggregate hash disagrees with completion summary: {table}")
    if len(rows) != len(expected) or _count(summary.get("f_test_rows"), "f_test_rows") != len(rows):
        raise ValueError(f"Final F-test row count differs from frozen plan: {folder}")
    seen, converted = set(), []
    for line, raw in enumerate(rows, 2):
        identity = tuple(raw[k] for k in ("feature_id", "configuration_id", "comparison_block"))
        if identity not in expected or identity in seen:
            raise ValueError(f"Missing, unexpected or duplicate ROI/configuration/contrast: {table}:{line}")
        seen.add(identity)
        if (raw["analysis"] != registry["analysis"] or raw["comparison_age_view"] != experiment["age_view"]
                or any(raw[k] != registry[k] for k in ("atlas", "roi_statistic"))):
            raise ValueError(f"F-test row disagrees with frozen analysis: {table}:{line}")
        if not all(raw[k] for k in ("cohort_id", "cohort_sha256", "null_reference_id",
                                   "comparison_full_model_id", "comparison_null_model_id")):
            raise ValueError(f"Missing cohort/model reference: {table}:{line}")
        if raw["comparison_requested_method"] != "partial_f":
            raise ValueError(f"Saved requested comparison is not partial_f: {table}:{line}")
        config = configs[raw["configuration_id"]]
        if any(k in config and not _same_saved(raw.get(k),config[k]) for k in (*CONTEXT,*NORMALIZATION)):
            raise ValueError(f"Row configuration/normalization differs from frozen context: {table}:{line}")
        kind = "interaction" if raw["comparison_block"] == "interaction" else "primary"
        ref_id = run.get("feature_null_references",{}).get(raw["configuration_id"],{}).get("fixed",{}).get(raw["feature_id"],{}).get(kind)
        reference = run.get("null_references",{}).get(ref_id,{})
        full = run.get("models",{}).get("fixed",{}).get("full",{})
        if (ref_id != raw["null_reference_id"] or not reference
                or any(_text(raw[k]) != _text(reference.get(k)) for k in ("cohort_id","cohort_sha256"))
                or raw["comparison_null_model_id"] != reference.get("null_model_id")
                or raw["comparison_null_formula"] != reference.get("null_formula")
                or raw["comparison_full_model_id"] != full.get("model_id")
                or raw["comparison_full_formula"] != full.get("fixed_formula")
                or _count(raw["n_observations"],"n_observations") != reference.get("n_observations")
                or any(not _same_saved(raw.get(k),reference.get("normalization",{}).get(k)) for k in NORMALIZATION)):
            raise ValueError(f"F-test reference/model/cohort differs from frozen plan: {table}:{line}")
        normalized = registry["global_field_normalization"] == "normalized"
        flag = str(raw["normed_global_field"]).lower()
        if (flag not in (("true", "1", "1.0") if normalized else ("false", "0", "0.0"))
                or raw["normalization_method"] != ("divide" if normalized else "none")
                or _text(raw["normalization_column"]) != ("magnE_mean_brain_mean" if normalized else "")):
            raise ValueError(f"Inconsistent field normalization: {table}:{line}")
        row = dict(raw, normalization_column=_text(raw["normalization_column"]))
        row.update({key: _number(raw.get(key), key) for key in NUMBERS})
        row.update({key: _count(raw[key], key) for key in COUNTS})
        if (row["n_observations"]+row["n_dropped"] != row["n_input"] or row["n_missing"] != row["n_dropped"]
                or row["n_people"] > row["n_observations"]):
            raise ValueError(f"Inconsistent finite-cohort counts: {table}:{line}")
        if row["comparison_status"] not in ("ok", "unavailable", "failed"):
            raise ValueError(f"Invalid comparison status: {table}:{line}")
        available = (row["comparison_status"] == "ok" and row["comparison_method"] == "partial_f"
                     and row["comparison_relation"] == "null_nested_in_full")
        cohens_f_squared = None
        if available:
            f, p, dfn, dfd, r2 = (row[key] for key in ("comparison_f_statistic", "comparison_f_p_value",
                "comparison_f_df_num", "comparison_f_df_den", "comparison_partial_r_squared"))
            if None in (f,p,dfn,dfd,r2) or f < 0 or not 0 <= p <= 1 or dfn <= 0 or dfd <= 0 or not 0 <= r2 <= 1:
                raise ValueError(f"Invalid available partial F result: {table}:{line}")
            if not math.isclose(r2, f/(f+dfd/dfn), rel_tol=1e-8, abs_tol=1e-10):
                raise ValueError(f"Partial R-squared disagrees with F/df: {table}:{line}")
            full_rank = _count(row["comparison_full_rank"],"comparison_full_rank")
            null_rank = _count(row["comparison_null_rank"],"comparison_null_rank")
            compared_n = _count(row["comparison_n_observations"],"comparison_n_observations")
            full_rss, null_rss = row["comparison_full_rss"],row["comparison_null_rss"]
            if (compared_n != row["n_observations"] or dfn != full_rank-null_rank or dfd != compared_n-full_rank
                    or dfn != int(dfn) or dfd != int(dfd) or None in (full_rss,null_rss)
                    or full_rss <= 0 or null_rss <= 0 or null_rss < full_rss-1e-9):
                raise ValueError(f"F-test ranks/RSS/degrees of freedom disagree with sample size: {table}:{line}")
            expected_f = max(0,null_rss-full_rss)/dfn/(full_rss/dfd)
            if (not math.isclose(f,expected_f,rel_tol=1e-8,abs_tol=1e-9)
                    or not math.isclose(r2,max(0,null_rss-full_rss)/null_rss,rel_tol=1e-8,abs_tol=1e-10)):
                raise ValueError(f"Saved F/partial R-squared disagree with residual sums of squares: {table}:{line}")
            # Older aggregates lack this field; derive it from this contrast's
            # saved RSS without changing source tables or F-test availability.
            effect = max(0,null_rss-full_rss)/full_rss
            if math.isfinite(effect):
                cohens_f_squared = effect
        supplied_effect = row["comparison_cohens_f_squared"]
        if supplied_effect is not None and (supplied_effect < 0 or cohens_f_squared is None
                or not math.isclose(supplied_effect,cohens_f_squared,rel_tol=1e-8,abs_tol=1e-10)):
            raise ValueError(f"Saved Cohen's f-squared disagrees with eligible residual sums of squares: {table}:{line}")
        reason = "" if available else (_text(raw["comparison_reason"]) or "comparison_not_eligible")
        row.update(comparison_available=available, comparison_reason=reason, comparison_q_value=None,
                   comparison_cohens_f_squared=cohens_f_squared,
                   global_field_normalization=registry["global_field_normalization"], normed_global_field=normalized,
                   master_family=experiment["master_family"], source_master_path=source["path"],
                   source_master_sha256=source["sha256"], source_table=str(table), source_row=line)
        converted.append(row)
    if seen != expected:
        raise ValueError(f"Missing required F-test contrasts: {folder}")
    primary = {(r["feature_id"], r["configuration_id"]): r for r in converted if r["comparison_block"] == experiment["block"]}
    for row in converted:
        if row["comparison_block"] != "interaction":
            continue
        pair = primary[row["feature_id"], row["configuration_id"]]
        if (any(row[k] != pair[k] for k in ("cohort_id", "cohort_sha256", "comparison_full_model_id",
                                           "comparison_full_formula", "n_observations", "n_people"))
                or row["null_reference_id"] == pair["null_reference_id"]
                or row["comparison_null_model_id"] == pair["comparison_null_model_id"]):
            raise ValueError(f"Interaction must reuse full fit/cohort and a distinct null: {folder}")
        for field in ("comparison_full_rss", "comparison_full_rank"):
            first, second = row[field], pair[field]
            if ((first is None) != (second is None)
                    or first is not None and not math.isclose(first,second,rel_tol=1e-9,abs_tol=1e-10)):
                raise ValueError(f"Interaction does not reuse primary full-model RSS/rank: {folder}")
    provenance = {**{k: experiment[k] for k in ("block", "age_view", "master_family", "job_id")},
                  **registry, "status": "complete", "result_directory": str(folder),
                  "source_master_path": source["path"], "source_master_sha256": source["sha256"],
                  "f_tests_sha256": saved_hash, "f_test_rows": len(rows), "f_test_blocks": blocks,
                  "configuration_sha256": configuration_hashes,
                  "full_formula": converted[0]["comparison_full_formula"],
                  "null_formulas": {b: next(r["comparison_null_formula"] for r in converted if r["comparison_block"] == b) for b in blocks}}
    return converted, provenance


def _shared_full_signature(rows, block):
    return {(r["feature_id"],r["configuration_id"]):
            (tuple(_text(r.get(k)) for k in (*CONTEXT,*NORMALIZATION,"cohort_id","cohort_sha256",*COUNTS)),
             r["comparison_full_rss"],r["comparison_full_rank"])
            for r in rows if r["comparison_block"] == block}


def _same_grid(first, second):
    if first.keys() != second.keys():
        return False
    for key, (context, rss, rank) in first.items():
        other_context, other_rss, other_rank = second[key]
        if context != other_context:
            return False
        for a,b in ((rss,other_rss),(rank,other_rank)):
            if (a is None) != (b is None) or a is not None and not math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-10):
                return False
    return True


def _bh(rows):
    family = sorted((r for r in rows if r["comparison_available"]), key=lambda r: r["comparison_f_p_value"])
    previous, size = 1.0, len(family)
    for index in range(size-1, -1, -1):
        previous = min(previous, family[index]["comparison_f_p_value"]*size/(index+1))
        family[index]["comparison_q_value"] = previous
    return size


def _csv(path, rows):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "NaN" if v is None else json.dumps(v, ensure_ascii=False)
                             if isinstance(v, (list, dict)) else v for k, v in row.items()})


def build_fscore_report(run_dir, output_dir=None, *, title="Nested F-test review", alpha=.05):
    """Validate twelve experiments and export every row with globally fixed BH q."""
    if isinstance(alpha, bool) or not isinstance(alpha, (int,float)) or not math.isfinite(alpha) or not 0 < alpha <= 1:
        raise ValueError("alpha must satisfy 0 < alpha <= 1")
    root = Path(run_dir).expanduser().resolve(strict=True)
    output = Path(output_dir).expanduser().resolve() if output_dir is not None else root / "report_fscore"
    if output.exists():
        raise FileExistsError(f"Report already exists; choose a fresh output directory: {output}")
    reader = _Reader()
    experiments = _experiments(reader, root)
    rows, provenance, matrices, names, paths, hypotheses = [], [], {}, set(), set(), set()
    common_full, common_modes = {}, None
    for experiment in experiments:
        analyses, matrix = _analyses(reader, experiment)
        family = experiment["master_family"]
        if family in matrices and matrices[family] != matrix:
            raise ValueError(f"Incomplete master/normalization matrix across experiments: {family}")
        matrices[family] = matrix
        if common_modes is not None and matrix[1] != common_modes:
            raise ValueError("Inconsistent normalization modes across source families")
        common_modes = matrix[1]
        for registry in analyses:
            if registry["analysis"] in names:
                raise ValueError(f"Duplicate analysis name across F-score batches: {registry['analysis']}")
            names.add(registry["analysis"])
            path = (experiment["batch_directory"] / "lmm" / registry["analysis"] / "f_tests.csv").resolve()
            if path in paths:
                raise ValueError(f"Duplicate final F-test source table: {path}")
            paths.add(path)
            loaded, source = _load_analysis(reader, experiment, registry)
            shared_key = tuple(experiment[k] for k in ("age_view","master_family")) + tuple(
                registry[k] for k in ("atlas","roi_statistic","global_field_normalization"))
            signature = (source["source_master_sha256"],source["full_formula"],
                         source["configuration_sha256"],
                         _shared_full_signature(loaded,experiment["block"]))
            if shared_key in common_full:
                previous = common_full[shared_key]
                if signature[:3] != previous[:3] or not _same_grid(signature[3],previous[3]):
                    raise ValueError(f"Cross-block source/full-model/ROI/cohort/RSS grid differs: {shared_key}")
            else:
                common_full[shared_key] = signature
            for row in loaded:
                key = tuple(str(row.get(k,"")) for k in ("source_master_sha256", "comparison_block", "comparison_age_view",
                             "atlas", "roi_statistic", "feature_id", *CONTEXT, *NORMALIZATION))
                if key in hypotheses:
                    raise ValueError(f"Duplicate F-test hypothesis across sources: {key}")
                hypotheses.add(key)
            rows.extend(loaded)
            provenance.append(source)
    if {r["comparison_block"] for r in rows} != {*BLOCKS, "interaction"}:
        raise ValueError("Missing required F-test contrasts")
    available = _bh(rows)
    counts = dict(experiments=len(experiments), analyses=len(names), f_test_rows=len(rows), available=available,
                  unavailable=len(rows)-available,
                  nominal_significant=sum(r["comparison_available"] and r["comparison_f_p_value"]<=alpha for r in rows),
                  bh_significant=sum(r["comparison_q_value"] is not None and r["comparison_q_value"]<=alpha for r in rows))
    groups = defaultdict(list)
    facets = ("comparison_block", "comparison_age_view", "atlas", "roi_statistic", "global_field_normalization")
    for row in rows:
        groups[tuple(row[k] for k in facets)].append(row)
    overview = []
    for key, group in sorted(groups.items()):
        valid = [r for r in group if r["comparison_available"]]
        overview.append({**dict(zip(facets,key)), "n_results":len(group), "n_available":len(valid),
                         "n_unavailable":len(group)-len(valid),
                         "n_nominal_significant":sum(r["comparison_f_p_value"]<=alpha for r in valid),
                         "n_bh_significant":sum(r["comparison_q_value"]<=alpha for r in valid),
                         "min_p":min((r["comparison_f_p_value"] for r in valid),default=None),
                         "min_q":min((r["comparison_q_value"] for r in valid),default=None)})
    generated = datetime.now(ZoneInfo("America/Chicago")).isoformat()
    payload = dict(title=title, generated_at=generated, alpha=alpha, counts=counts, fdr_description=FDR_DESCRIPTION,
                   caveats=CAVEATS, columns=DISPLAY, rows=[[r.get(k) for k in DISPLAY] for r in rows], provenance=provenance)
    template_path = Path(__file__).with_name("fscore_report_template.html")
    template = template_path.read_text(encoding="utf-8")
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",",":"))
    for literal, escaped in (("&","\\u0026"),("<","\\u003c"),(">","\\u003e"),("\u2028","\\u2028"),("\u2029","\\u2029")):
        encoded = encoded.replace(literal,escaped)
    rendered = template.replace("__FSCORE_TITLE__",html.escape(title,quote=True)).replace("__FSCORE_DATA__",encoded)
    reader.unchanged()
    output.parent.mkdir(parents=True,exist_ok=True)
    output.mkdir(exist_ok=False)
    for filename, data in (("f_scores.csv",rows),("overview.csv",overview),("provenance.csv",provenance)):
        _csv(output / filename,data)
    (output / "index.html").write_text(rendered,encoding="utf-8")
    reader.unchanged()
    result = dict(schema_version=1,status="complete",title=title,generated_at=generated,alpha=alpha,
                  run_directory=str(root),output_directory=str(output),counts=counts,fdr_method="bh",
                  fdr_family_definition=FDR_DESCRIPTION,fdr_family_size=available,caveats=CAVEATS,
                  inputs=list(reader.sources.values()),provenance=provenance,
                  unavailable_reasons=dict(Counter(r["comparison_reason"] for r in rows if not r["comparison_available"])),
                  report_code_sha256={str(p):_hash(p) for p in (Path(__file__),template_path)},
                  artifacts={p.name:dict(sha256=_hash(p),bytes=p.stat().st_size) for p in sorted(output.iterdir())})
    with (output / "manifest.json").open("x",encoding="utf-8") as stream:
        json.dump(result,stream,indent=2,ensure_ascii=False,allow_nan=False)
        stream.write("\n")
    return result
