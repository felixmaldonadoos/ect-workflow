"""Static, paginated PDF companion to the saved-results HTML review.

Matplotlib is imported only when a PDF is requested. The renderer consumes
the already collected report payload and performs no fitting or inference.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import math
import json
from pathlib import Path
import textwrap


def _number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _format(value):
    number = _number(value)
    if number is None:
        return "--" if value is None or value == "" else str(value)
    if number == 0:
        return "0"
    return f"{number:.4g}"


def _chunks(values, size):
    for start in range(0, len(values), size):
        yield values[start:start + size]


def _cell(value, width):
    return "\n".join(textwrap.wrap(str(value if value is not None else "--"), width,
                                   break_long_words=True, break_on_hyphens=False)) or "--"


class _Writer:
    def __init__(self, pdf, plt, title):
        self.pdf, self.plt, self.title = pdf, plt, title
        self.pages = 0

    def figure(self, title, context=""):
        figure = self.plt.figure(figsize=(11.7, 8.3))
        figure.text(.035, .965, title, fontsize=13, weight="bold", va="top")
        if context:
            figure.text(.035, .925, textwrap.fill(context, 165), fontsize=7.2, va="top", color="#405465")
        return figure

    def save(self, figure):
        self.pages += 1
        figure.text(.035, .025, self.title, fontsize=6.5, color="#526473")
        figure.text(.965, .025, f"Page {self.pages}", fontsize=6.5, ha="right", color="#526473")
        try:
            self.pdf.savefig(figure)
        finally:
            self.plt.close(figure)

    def text(self, title, paragraphs, context=""):
        lines = []
        for paragraph in paragraphs:
            lines.extend(textwrap.wrap(str(paragraph), 145, break_long_words=True, break_on_hyphens=False) or [""])
            lines.append("")
        for part, page in enumerate(_chunks(lines or ["No records available."], 34), 1):
            figure = self.figure(title + (f" | continued {part}" if part > 1 else ""), context)
            figure.text(.04, .855, "\n".join(page), fontsize=8.5, va="top", linespacing=1.4)
            self.save(figure)

    def table(self, title, columns, rows, context="", widths=None):
        if not rows:
            self.text(title, ["No results meet this selection."], context)
            return
        widths = widths or [1] * len(columns)
        total = sum(widths)
        widths = [width / total for width in widths]
        wrap_widths = [max(5, round(173 * width)) for width in widths]
        prepared = []
        for row in rows:
            wrapped = [_cell(value, width).split("\n") for value, width in zip(row, wrap_widths)]
            for start in range(0, max(map(len, wrapped)), 30):
                prepared.append(["\n".join(cell[start:start + 30]) for cell in wrapped])
        page, height = [], 0
        pages = []
        # Allocate vertical space by actual wrapped line count, not source-row count.
        for row in prepared:
            cost = max(cell.count("\n") + 1 for cell in row)
            if page and height + cost > 35:
                pages.append(page)
                page, height = [], 0
            page.append((row, cost))
            height += cost
        if page:
            pages.append(page)
        for part, page in enumerate(pages, 1):
            figure = self.figure(f"{title} | {part}/{len(pages)}", context)
            axis = figure.add_axes([.035, .075, .93, .755])
            axis.set_axis_off()
            table = axis.table(cellText=[row for row, _ in page], colLabels=columns,
                               colWidths=widths, cellLoc="left", loc="upper left", bbox=[0, 0, 1, 1])
            table.auto_set_font_size(False)
            table.set_fontsize(6.6)
            height_units = 2 + sum(cost + .5 for _, cost in page)
            for (row_index, column), cell in table.get_celld().items():
                cell.set_edgecolor("#dbe3e9")
                cell.set_linewidth(.35)
                cell.set_text_props(va="center")
                if row_index == 0:
                    cell.set_facecolor("#e9f0f5")
                    cell.set_text_props(weight="bold")
                    cell.set_height(2 / height_units)
                else:
                    cell.set_facecolor("#f7f9fb" if row_index % 2 else "white")
                    cell.set_height((page[row_index - 1][1] + .5) / height_units)
            self.save(figure)


FACET = ("atlas", "roi_level", "field_name", "outcome", "normalization_method", "normalization_column",
         "normed_global_field", "asf", "dataset_root")
REGRESSION_FACET = (*FACET, "distribution_family", "link_function", "coefficient_scale", "formula_name", "full_formula", "null_formula")
CONFIG = ("analysis", "roi_statistic", "model_type_dir", "step", "threshold")


def _key(row, keys):
    return tuple(str(row.get(key, "")) for key in keys)


def _context(key, fields=FACET):
    return " | ".join(
        f"{name}: {value or '--'}" for name, value in zip(fields, key))


def _configuration_label(row):
    original_model = str(row.get("model_type_dir", ""))
    model = {"skin_double": "dbl", "skin_single": "sgl"}.get(original_model, original_model.removeprefix("skin_"))
    step = str(row.get("step", "")).removeprefix("step_")
    return "\n".join([_cell(model, 9), f"s{step}/{row.get('threshold', '')}"])


def _roi_label(row):
    """Keep atlas names and bilateral/network identities visible without a lookup."""
    identifier = str(row.get("roi", ""))
    name = str(row.get("roi_name") or identifier)
    details = " / ".join(str(row[key]) for key in ("hemi", "network") if row.get(key))
    label = identifier if name == identifier else f"{identifier}: {name}"
    return f"{label} [{details}]" if details else label


def _matrices(writer, rows, kind, alpha, terms, numpy, colors, patches):
    groups = defaultdict(list)
    facet_fields = FACET if kind == "spearman" else REGRESSION_FACET
    for row in rows:
        if kind == "spearman":
            groups[(*_key(row, FACET), str(row.get("value_type", "raw")), "rho")].append((row, "rho"))
        else:
            for term in terms:
                groups[(*_key(row, facet_fields), str(row.get("sex_effect_choice", "")), term)].append((row, term))
    pages = 0
    for facet, entries in sorted(groups.items()):
        configurations, cells, roi_metadata = {}, {}, {}
        for row, term in entries:
            key = _key(row, CONFIG)
            configurations[key] = row
            pair = (str(row["roi"]), key)
            if pair in cells:
                raise ValueError(f"Duplicate PDF matrix cell: {kind}: {facet}: {pair}")
            cells[pair] = row
            roi_metadata.setdefault(str(row["roi"]), row)
        columns = sorted(configurations)
        rois = sorted({pair[0] for pair in cells})
        term = facet[-1]
        values = []
        for row, _ in entries:
            value = _number(row.get("rho")) if kind == "spearman" else _number(row.get("terms", {}).get(term, {}).get("estimate"))
            if value is not None and (kind == "spearman" or row.get("status") == "ok"):
                values.append(abs(value))
        limit = 1.0 if kind == "spearman" else max(values, default=1.0) or 1.0
        cmap = writer.plt.get_cmap("RdBu_r").copy()
        cmap.set_bad("white")
        context = _context(facet[:len(facet_fields)], facet_fields) + f" | {'values' if kind == 'spearman' else 'sex treatment'}: {facet[-2]} | term: {term}"
        for column_start in range(0, len(columns), 36):
            selected_columns = columns[column_start:column_start + 36]
            for row_start in range(0, len(rois), 42):
                selected_rois = rois[row_start:row_start + 42]
                grid = numpy.full((len(selected_rois), len(selected_columns)), numpy.nan)
                invalid, missing, significant = [], [], []
                for i, roi in enumerate(selected_rois):
                    for j, configuration in enumerate(selected_columns):
                        row = cells.get((roi, configuration))
                        if row is None:
                            missing.append((i, j))
                            continue
                        coefficient = row if kind == "spearman" else row.get("terms", {}).get(term, {})
                        value = _number(coefficient.get("rho" if kind == "spearman" else "estimate"))
                        p = _number(coefficient.get("p_value"))
                        if kind == "lmm" and row.get("status") != "ok":
                            invalid.append((i, j))
                        elif value is None or p is None:
                            missing.append((i, j))
                        else:
                            grid[i, j] = value
                            if p <= alpha:
                                significant.append((i, j))
                title = ("Spearman ROI matrix" if kind == "spearman" else f"Regression ROI matrix: {term}")
                figure = writer.figure(title, context)
                labels = [_roi_label(roi_metadata[roi]) for roi in selected_rois]
                named = any(label != roi for label, roi in zip(labels, selected_rois))
                left = .39 if named else .18
                axis = figure.add_axes([left, .18, .92 - left, .62])
                image = axis.imshow(numpy.ma.masked_invalid(grid), cmap=cmap,
                                    norm=colors.TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit),
                                    interpolation="nearest", aspect="auto")
                axis.set_yticks(range(len(selected_rois)), labels, fontsize=5 if named else 6)
                axis.set_xticks(range(len(selected_columns)), [_configuration_label(configurations[c]) for c in selected_columns], fontsize=6.0)
                axis.tick_params(length=0)
                # Label each contiguous method band once, rather than repeating
                # its name in every narrow configuration column.
                band_start = 0
                while band_start < len(selected_columns):
                    method = str(configurations[selected_columns[band_start]].get("roi_statistic", "unknown"))
                    band_end = band_start + 1
                    while band_end < len(selected_columns) and str(configurations[selected_columns[band_end]].get("roi_statistic", "unknown")) == method:
                        band_end += 1
                    axis.text((band_start + band_end - 1) / 2, 1.015, method,
                              transform=axis.get_xaxis_transform(), ha="center", va="bottom",
                              fontsize=7, clip_on=False)
                    if band_start:
                        axis.axvline(band_start - .5, color="#526473", linewidth=.6)
                    band_start = band_end
                for i, j in missing:
                    axis.add_patch(patches.Rectangle((j - .5, i - .5), 1, 1, facecolor="white", edgecolor="#c7d0d8", hatch="///", linewidth=.15))
                for i, j in invalid:
                    axis.add_patch(patches.Rectangle((j - .5, i - .5), 1, 1, facecolor="#cbd1d6", edgecolor="white", linewidth=.1))
                    axis.text(j, i, "x", ha="center", va="center", fontsize=5)
                if significant:
                    axis.scatter([j for i, j in significant], [i for i, j in significant], c="black", s=3, marker="o")
                color_axis = figure.add_axes([.94, .24, .012, .48])
                colorbar = figure.colorbar(image, cax=color_axis)
                colorbar.ax.tick_params(labelsize=6)
                colorbar.set_label("Spearman rho" if kind == "spearman" else "Coefficient: " + ("log-mean CGI change" if entries[0][0].get("link_function") == "log" else "CGI change"), fontsize=7)
                figure.text(.035, .115, f"ROIs {row_start + 1}-{row_start + len(selected_rois)}/{len(rois)}; "
                            f"configurations {column_start + 1}-{column_start + len(selected_columns)}/{len(columns)}. "
                            f"Black dot: ordinary p <= {alpha:g}. Gray x: invalid inference. Hatching: unavailable.", fontsize=7)
                figure.text(.035, .08, "Top: ROI summary method. Bottom: simulation model / step/threshold. "
                            "dbl = skin_double; sgl = skin_single. Each regression family/link has a separate coefficient scale.", fontsize=6.5)
                writer.save(figure)
                pages += 1
    return pages


def write_pdf(payload, path, terms=("E", "E:ef_sf")):
    """Write every selected significant result and every ROI matrix to a new PDF.

    Large tables and matrices are paginated, never silently truncated. The
    PDF contains selected regression terms; full coefficient tables remain
    in the companion CSVs. Ordinary p-values determine significance.
    """
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import colors, patches, pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    import numpy

    path = Path(path)
    terms = tuple(dict.fromkeys(str(term) for term in terms))
    if not terms or any(not term for term in terms):
        raise ValueError("PDF regression terms must be nonempty strings.")
    summary = payload.get("summary", {})
    alpha = float(summary.get("alpha", .05))
    if not math.isfinite(alpha) or not 0 < alpha <= 1:
        raise ValueError("PDF significance cutoff must satisfy 0 < alpha <= 1.")
    spearman, lmm = payload.get("spearman", []), payload.get("lmm", [])
    title = summary.get("title", "Analysis review")
    significant_spear = [row for row in spearman if _number(row.get("rho")) is not None
                         and _number(row.get("p_value")) is not None and float(row["p_value"]) <= alpha]
    significant_lmm = [(row, term, row.get("terms", {}).get(term, {})) for row in lmm for term in terms
                       if row.get("status") == "ok" and _number(row.get("terms", {}).get(term, {}).get("estimate")) is not None
                       and _number(row.get("terms", {}).get(term, {}).get("p_value")) is not None
                       and float(row["terms"][term]["p_value"]) <= alpha]
    counts = {"spearman_significant_rows": len(significant_spear), "lmm_significant_rows": len(significant_lmm),
              "spearman_matrix_rows": len(spearman), "lmm_matrix_rows": len(lmm) * len(terms),
              "matrix_cells": len(spearman) + len(lmm) * len(terms)}
    sections = ["Overview", "Fit diagnostics", "Significant Spearman results", "Significant regression results", "ROI matrices", "Provenance"]
    # Exclusive creation also protects standalone use of this renderer.
    with path.open("xb") as stream, matplotlib.rc_context({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "text.usetex": False, "text.parse_math": False}), PdfPages(
            stream, metadata={"Title": title, "Author": "ect-workflow saved-result reporter", "Subject": "Static companion to HTML analysis review"}) as pdf:
        writer = _Writer(pdf, plt, title)
        writer.text(title, [
            f"Generated: {summary.get('generated_at', 'not recorded')}",
            f"Saved results: {len(spearman):,} Spearman hypotheses; {len(lmm):,} regression fits.",
            f"Significance: ordinary p_value <= {alpha:g}. Permutation p-values and any adjusted values are secondary columns. "
            f"FDR method: {summary.get('fdr_method', 'none')}. PDF regression terms: {', '.join(terms)}.",
            f"All {len(significant_spear):,} qualifying Spearman rows and {len(significant_lmm):,} qualifying selected-term regression rows are tabulated. "
            "ROI matrices include all saved results, including nonsignificant results and failed fits, with automatic pagination.",
            "This is a static companion report. The HTML retains interactive filters and exact row inspection. Full CSV exports retain "
            "every result and coefficient term. Matrix colors summarize saved effects; exact numerical values are available in the CSVs.",
            "Coefficient inference and AIC eligibility are separate. Convergence alone does not establish valid coefficient inference. "
            "Provisional AIC results must retain their diagnostic qualification.",
            "For E + E:ef_sf without centering, the E coefficient is conditional on ef_sf = 0. "
            "Identity coefficients describe CGI change; log-link coefficients describe log mean CGI change and are not response-scale effects. "
            "Regression coefficients and unadjusted Spearman correlations estimate different associations. Related configurations are "
            "sensitivity analyses, not independent replications. ROI definitions are compared within an atlas.",
            summary.get("fdr_description", "No adjustment-family information available."),
            *[f"Note: {warning}" for warning in summary.get("warnings", [])],
        ])
        overview = payload.get("overview", [])
        writer.table("Analysis inventory", ["Kind", "Analysis", "Sex", "Formula", "Family/link", "Results", "Valid", "Failed", "p sig", "E:int sig", "n / people", "Prov. AIC", "normed_global_field"],
                     [[r.get("kind"), r.get("analysis"), r.get("sex_effect_choice") or "--", r.get("formula_name") or "--", "/".join(str(r.get(key) or "--") for key in ("distribution_family", "link_function")), r.get("n_results"), r.get("n_valid"), r.get("n_failed"),
                       r.get("n_significant"), r.get("n_interaction_significant"), f"{_format(r.get('n'))} / {_format(r.get('n_people'))}", r.get("aic_provisional_count"), r.get("normed_global_field")]
                      for r in overview], "Regression p sig refers to the E coefficient; E:int sig refers to E:ef_sf. Counts use the generation cutoff, not an HTML filter.",
                     widths=[.6, 1.8, .5, .9, 1, .6, .6, .6, .6, .6, .9, .7, 1.2])
        diagnostics = Counter((r.get("atlas", ""), r.get("roi_statistic", ""), r.get("sex_effect_choice", ""), r.get("link_function", ""), r.get("distribution_family", ""), r.get("status", "unknown"), r.get("error") or "--") for r in lmm)
        writer.table("Regression fit diagnostics", ["Atlas", "Method", "Sex", "Link", "Family", "Status", "Count", "Saved diagnostic"],
                     [[*key[:6], count, key[6]] for key, count in sorted(diagnostics.items())],
                     "All attempted ROI fits are included. A saved status of failed means unavailable Wald inference and remains failed even if converged is true. Convergence and boundary diagnostics are retained separately in the HTML and CSVs.", widths=[1.2, 1, .5, .6, .7, .7, .5, 3])
        groups = defaultdict(list)
        for row in significant_spear:
            groups[_key(row, FACET)].append(row)
        if not groups:
            writer.text("Significant Spearman results", [f"No saved ordinary p-values meet p <= {alpha:g}."])
        for facet, rows in sorted(groups.items()):
            rows.sort(key=lambda r: (r["p_value"], str(r.get("roi"))))
            has_q = any(_number(row.get("q_value")) is not None for row in rows)
            columns = ["Method", "ROI", "Values", "Model", "Step", "Thr", "rho", "r_squared", "p", "Perm p"] + (["q"] if has_q else [])
            values = [[r.get("roi_statistic"), _roi_label(r), r.get("value_type"), r.get("model_type_dir"), r.get("step"), r.get("threshold"),
                       _format(r.get("rho")), _format(r.get("r_squared")), _format(r.get("p_value")), _format(r.get("p_permutation"))] + ([_format(r.get("q_value"))] if has_q else []) for r in rows]
            writer.table("Significant Spearman results", columns, values, _context(facet), widths=[1.1, 1.4, .7, 1.1, .7, .5, .7, .8, .8, .8] + ([.8] if has_q else []))
        groups = defaultdict(list)
        for row, term, coefficient in significant_lmm:
            groups[(*_key(row, REGRESSION_FACET), str(row.get("sex_effect_choice", "")), term)].append((row, coefficient))
        if not groups:
            writer.text("Significant regression results", [f"No valid coefficients for {', '.join(terms)} meet ordinary p <= {alpha:g}."])
        for facet, rows in sorted(groups.items()):
            rows.sort(key=lambda item: (item[1]["p_value"], str(item[0].get("roi"))))
            has_q = any(_number(coef.get("q_value")) is not None for _, coef in rows)
            columns = ["Method", "ROI", "Model", "Step", "Thr", "Estimate", "CI low", "CI high", "p", "Prov. AIC"] + (["q"] if has_q else [])
            values = [[r.get("roi_statistic"), _roi_label(r), r.get("model_type_dir"), r.get("step"), r.get("threshold"),
                       _format(c.get("estimate")), _format(c.get("ci_low")), _format(c.get("ci_high")), _format(c.get("p_value")),
                       "yes" if r.get("aic_provisional") else "no" if r.get("aic_provisional") is False else "unknown"] + ([_format(c.get("q_value"))] if has_q else [])
                      for r, c in rows]
            writer.table("Significant regression results", columns, values, _context(facet[:len(REGRESSION_FACET)], REGRESSION_FACET) + f" | sex: {facet[-2]} | coefficient: {facet[-1]}",
                         widths=[1.1, 1.4, 1.1, .7, .5, .8, .8, .8, .8, .7] + ([.8] if has_q else []))
        matrix_pages = _matrices(writer, spearman, "spearman", alpha, terms, numpy, colors, patches)
        matrix_pages += _matrices(writer, lmm, "lmm", alpha, terms, numpy, colors, patches)
        provenance_lines = [f"Spearman run: {summary.get('spearman_run') or 'not supplied'}", f"Regression run: {summary.get('lmm_run') or 'not supplied'}",
                            "The report reads final aggregate tables only. It does not refit models or alter source results. "
                            "The companion manifest.json records input and output hashes; full metadata is retained in the CSV exports."]
        for record in payload.get("provenance", []):
            provenance_lines.extend([f"{record.get('kind')} / {record.get('analysis')} | status: {record.get('status')} | master match: {record.get('source_master_match')}",
                                     f"Saved master SHA256: {record.get('source_master_sha256') or 'unknown'}",
                                     f"Source master: {record.get('source_master_path') or 'unknown'}",
                                     f"Saved result directory: {record.get('result_directory') or 'unknown'}"])
            if record.get("kind") == "lmm":
                provenance_lines.append("Regression model descriptors: " + json.dumps(record.get("model_descriptors", []), sort_keys=True))
                provenance_lines.append("Regression full/null formulas: " + json.dumps(record.get("model_formulas", []), sort_keys=True))
        writer.text("Provenance", provenance_lines)
        pages = writer.pages
    return {"pages": pages, **counts, "matrix_pages": matrix_pages, "terms": list(terms), "sections": sections,
            "significance": f"ordinary p_value <= {alpha:g}",
            "scope": "Overview, diagnostics, every significant selected-term result, all-ROI matrices, and provenance. Full numerical results remain in CSV exports."}
