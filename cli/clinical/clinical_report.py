#!/usr/bin/env python3
"""Create an Excel clinical report with Male, Female, and All columns.

Example (run in the simnibs_env environment)::

    python cli/clinical/clinical_report.py --clinical-path /path/to/clinical.xlsx

Age and sex describe unique participants at their earliest eligible course.
Placement and CGI describe treatment courses; session counts use all recorded
sessions within those courses. The input workbook is never modified.
Dependencies: pandas, numpy, matplotlib, and openpyxl.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


COURSE_KEYS = ["person_id", "series_num"]
SESSION_KEYS = [*COURSE_KEYS, "session_num"]
DOSE_COLUMNS = ["pulse_width_ms", "frequency_hz", "percent_charge"]
SUMMARY_ROWS = ["N (patients)", "N_courses", "N sessions total", "avg sessions per course",
                "BL/RUL", "cgi_start", "cgi_end", "cgi_change", "age", "es_sf", "Response"]
GROUPS = ("Male", "Female", "All")
RESPONSE_TYPES = ("none", "partial", "full", "complete")


def _require_columns(frame, columns, label):
    frame.columns = frame.columns.astype(str).str.strip()
    if frame.columns.has_duplicates:
        raise ValueError(f"{label} contains duplicate column names.")
    missing = set(columns).difference(frame.columns)
    if missing:
        raise ValueError(f"{label} is missing columns: {', '.join(sorted(missing))}")


def _text(values):
    return values.astype("string").str.strip().replace("", pd.NA)


def _numeric(values, name, *, integer=False, required=False):
    cleaned = values.map(lambda value: pd.NA if isinstance(value, str) and not value.strip() else value)
    number = pd.to_numeric(cleaned, errors="coerce").astype(float)
    invalid = (cleaned.notna() & number.isna()) | (number.notna() & ~np.isfinite(number))
    if integer:
        invalid |= number.notna() & number.mod(1).ne(0)
    if required:
        invalid |= number.isna()
    if invalid.any():
        kind = "finite integers or blanks" if integer else "finite numeric values or blanks"
        if required:
            kind = "nonmissing finite integers" if integer else "nonmissing finite numeric values"
        raise ValueError(f"{name} requires {kind}; found {int(invalid.sum())} invalid row(s).")
    return number


def _person_ids(values, name):
    ids = _text(values)
    if ids.isna().any():
        raise ValueError(f"{name} contains missing subject IDs.")
    # Match the project's person/scan convention without altering arbitrary IDs.
    return ids.str.replace(r"^(subj-[A-Za-z0-9]+-\d{3})-\d{3}$", r"\1", regex=True)


def _unique_records(frame, keys, label):
    """Collapse identical clinical records, but reject conflicting values."""
    frame = frame.drop_duplicates().copy()
    if frame.duplicated(keys).any():
        raise ValueError(f"{label} contains conflicting records for the same {', '.join(keys)}.")
    return frame


def load_clinical_data(clinical_path, *, cohort="eligible", placement_session=2, sf_sessions="representative"):
    """Return participant, course, and session tables plus inclusion metadata.

    Sheet1 provides courses; stimulus provides the representative session's
    placement, joined by participant and series_num. Missing values are retained
    and reported for each variable; outcomes never determine cohort membership.
    """
    path = Path(clinical_path).expanduser().resolve()
    if cohort not in {"eligible", "all"}:
        raise ValueError("cohort must be 'eligible' or 'all'.")
    if sf_sessions not in {"representative", "all"}:
        raise ValueError("sf_sessions must be 'representative' or 'all'.")
    if not isinstance(placement_session, int) or isinstance(placement_session, bool) or placement_session < 1:
        raise ValueError("placement_session must be a positive integer.")
    if not path.is_file():
        raise FileNotFoundError(f"Clinical workbook not found: {path}")
    if path.suffix.lower() != ".xlsx":
        raise ValueError("Clinical input must be an .xlsx workbook with Sheet1 and stimulus sheets.")
    with pd.ExcelFile(path) as workbook:
        # Normalize before pandas' NA parsing so the category "None" survives.
        courses = pd.read_excel(workbook, sheet_name="Sheet1", converters={
            "response_type": lambda value: value.strip().casefold() if isinstance(value, str) else value,
        }).dropna(how="all")
        sessions = pd.read_excel(workbook, sheet_name="stimulus").dropna(how="all")
    _require_columns(courses, ["subjid", "series_num", "age", "sex", "cgi_start", "cgi_end", "response_type"], "Sheet1")
    input_rows = len(courses)
    if cohort == "eligible":
        _require_columns(courses, ["in_stim", "batch_num"], "Sheet1")
        batch = _numeric(courses["batch_num"], "batch_num")
        courses = courses.loc[courses["in_stim"].eq(True) & batch.gt(0)].copy()
    selected_rows = len(courses)
    if courses.empty:
        raise ValueError("No clinical courses remain after cohort selection.")

    courses["person_id"] = _person_ids(courses["subjid"], "Sheet1")
    courses["series_num"] = _numeric(courses["series_num"], "series_num", integer=True, required=True)
    for column in ("age", "cgi_start", "cgi_end"):
        courses[column] = _numeric(courses[column], column)
    courses["sex"] = _text(courses["sex"]).str.upper().replace(
        {"M": "Male", "MALE": "Male", "F": "Female", "FEMALE": "Female"})
    courses["response_type"] = _text(courses["response_type"]).str.casefold()
    courses["cgi_change"] = _numeric(courses["cgi_start"] - courses["cgi_end"], "cgi_change")
    if "date_start" in courses:
        dates = courses["date_start"].map(lambda value: pd.NA if isinstance(value, str) and not value.strip() else value)
        parsed = pd.to_datetime(dates, errors="coerce")
        if (dates.notna() & parsed.isna()).any():
            raise ValueError("date_start contains invalid nonblank dates.")
        courses["date_start"] = parsed
    else:
        courses["date_start"] = pd.NaT
    clinical_columns = [*COURSE_KEYS, "date_start", "age", "sex", "cgi_start", "cgi_end", "cgi_change", "response_type"]
    courses = _unique_records(courses[clinical_columns], COURSE_KEYS, "Sheet1")

    _require_columns(sessions, ["subjid", "series_num", "session_num", "electrode_placement", *DOSE_COLUMNS], "stimulus")
    sessions["person_id"] = _person_ids(sessions["subjid"], "stimulus")
    sessions["series_num"] = _numeric(sessions["series_num"], "stimulus series_num", integer=True)
    sessions = sessions.merge(courses[COURSE_KEYS], on=COURSE_KEYS, how="inner", validate="many_to_one")
    sessions["session_num"] = _numeric(sessions["session_num"], "session_num", integer=True, required=True)
    sessions["electrode_placement"] = _text(sessions["electrode_placement"]).str.upper().replace({"BT": "BL"})
    for column in DOSE_COLUMNS:
        sessions[column] = sessions[column].map(lambda value: pd.NA if isinstance(value, str) and not value.strip() else value)
    sessions = _unique_records(sessions[[*SESSION_KEYS, "electrode_placement", *DOSE_COLUMNS]], SESSION_KEYS, "stimulus")
    representative = sessions["session_num"].eq(placement_session)
    sf_mask = representative if sf_sessions == "representative" else pd.Series(True, index=sessions.index)
    factors = pd.DataFrame({column: _numeric(sessions.loc[sf_mask, column], column) for column in DOSE_COLUMNS})
    scale = _numeric(factors["pulse_width_ms"] * factors["frequency_hz"] * factors["percent_charge"], "es_sf")
    sessions["es_sf"] = np.nan
    sessions.loc[sf_mask, "es_sf"] = scale
    placements = sessions.loc[representative, [*COURSE_KEYS, "electrode_placement", "es_sf"]]
    counts = sessions.groupby(COURSE_KEYS).size().rename("n_sessions").reset_index()
    courses = courses.merge(placements, on=COURSE_KEYS, how="left", validate="one_to_one").merge(
        counts, on=COURSE_KEYS, how="left", validate="one_to_one")
    courses["n_sessions"] = courses["n_sessions"].fillna(0).astype(int)
    courses = courses.sort_values(COURSE_KEYS, kind="stable").reset_index(drop=True)
    participants = (courses.sort_values(["person_id", "date_start", "series_num"], kind="stable", na_position="last")
                    .drop_duplicates("person_id").reset_index(drop=True))
    # Every course and session follows the participant's demographic group.
    sex_by_person = participants.set_index("person_id")["sex"]
    courses["sex"] = courses["person_id"].map(sex_by_person)
    sessions["sex"] = sessions["person_id"].map(sex_by_person)
    sessions = sessions.sort_values(SESSION_KEYS, kind="stable").reset_index(drop=True)
    sf_unit = f"one session-{placement_session} value per course" if sf_sessions == "representative" else "all recorded sessions"
    notes = [
        "Age and sex: one observation per participant, from the earliest dated selected course; "
        "lowest series_num breaks ties and is used when all start dates are missing.",
        f"Placement and CGI: one observation per selected treatment course. Placement uses session {placement_session}.",
        "Electrode placement labels are stripped, uppercased, and BT is combined with BL under BL.",
        "Male/M and Female/F labels are combined. All courses and sessions follow the participant's first-course sex.",
        "N sessions total counts distinct observed (participant, series_num, session_num) records in selected courses; "
        "avg sessions per course reports the mean ± sample SD of those counts across courses, "
        "including courses with no recorded sessions.",
        "BL/RUL is displayed as N=BL+RUL, BL/RUL counts, using representative placements per course. "
        "Other and missing placements are listed separately on the Placements sheet.",
        "CGI change is computed within each course as cgi_start - cgi_end, using courses with both scores observed.",
        "Response uses the recorded response_type for each course, normalized for case and surrounding whitespace. "
        "None, Partial, Full, and Complete are displayed as count(percent of all selected courses in that column's group). "
        "Missing and unrecognized responses appear as Missing and Other when present and remain in the denominator. "
        "Percentages are N/A when a group has no courses; numeric counts and fractions are on the Responses sheet.",
        "The response histogram counts courses in None, Partial, and Full/complete, combining full and complete. "
        "Bars stack Male (blue) and Female (orange), with counts shown for each sex in every group. "
        "Courses with missing or unrecognized response or sex labels are excluded from this plot and their number is noted.",
        f"The es_sf report row is the workflow's ef_sf: pulse_width_ms * frequency_hz * percent_charge, using {sf_unit}. "
        "Recorded units and percent-charge values are used without rescaling.",
        "SD is the sample standard deviation (ddof=1); it is unavailable for fewer than two observations.",
        "Each variable uses its available observations. Missing CGI at one time point does not remove the other. "
        "Details contains numeric means, sample SDs, observed N, and missing N.",
    ]
    missing_session = len(courses) - len(placements)
    if missing_session:
        notes.append(f"{missing_session} course(s) have no session {placement_session}; their placement is counted as Missing.")
    if participants["date_start"].isna().any():
        notes.append("Some participants lack start dates; their demographic record was selected by lowest series_num.")
    unknown_sex = int((~participants["sex"].isin(["Male", "Female"])).sum())
    if unknown_sex:
        notes.append(f"{unknown_sex} participant(s) have missing or other sex labels and contribute only to All.")
    metadata = {
        "clinical_path": str(path), "cohort": cohort,
        "cohort_rule": "in_stim == True and batch_num > 0" if cohort == "eligible" else "All course rows",
        "placement_session": placement_session, "sf_sessions": sf_sessions, "input_course_rows": input_rows,
        "selected_course_rows": selected_rows, "duplicate_course_rows_collapsed": selected_rows - len(courses),
        "n_participants": len(participants), "n_courses": len(courses), "n_sessions": len(sessions),
        "n_unclassified_sex": unknown_sex, "notes": notes,
    }
    return participants, courses, sessions, metadata


def _continuous(values):
    return {"n": int(values.notna().sum()), "missing": int(values.isna().sum()),
            "mean": values.mean(), "sd": values.std(ddof=1)}


def _mean_sd(statistics):
    mean = "N/A" if pd.isna(statistics["mean"]) else f"{statistics['mean']:.2f}"
    sd = "N/A" if pd.isna(statistics["sd"]) else f"{statistics['sd']:.2f}"
    return f"{mean} ± {sd}"


def _response_summary(values):
    """Use every course in the denominator, including missing responses."""
    total = len(values)
    counts = [(category, int(values.eq(category).sum())) for category in RESPONSE_TYPES]
    missing = int(values.isna().sum())
    other = int((values.notna() & ~values.isin(RESPONSE_TYPES)).sum())
    if missing:
        counts.append(("Missing", missing))
    if other:
        counts.append(("Other", other))
    lines, rows = [], []
    for category, count in counts:
        fraction = count / total if total else np.nan
        percent = f"{fraction:.1%}" if total else "N/A"
        lines.append(f"{category.capitalize()}: {count}({percent})")
        rows.append({"response_type": category, "count": count, "fraction": fraction, "total_courses": total})
    return "\n".join(lines), rows


def summarize(participants, courses, sessions, *, sf_sessions="representative", placement_session=2):
    """Build the three-column summary and numeric supporting tables."""
    if sf_sessions not in {"representative", "all"}:
        raise ValueError("sf_sessions must be 'representative' or 'all'.")
    summary, details, placements, responses = {}, [], [], []
    for group in GROUPS:
        people = participants if group == "All" else participants.loc[participants["sex"].eq(group)]
        series = courses if group == "All" else courses.loc[courses["sex"].eq(group)]
        visits = sessions if group == "All" else sessions.loc[sessions["sex"].eq(group)]
        bl = int(series["electrode_placement"].eq("BL").sum())
        rul = int(series["electrode_placement"].eq("RUL").sum())
        sessions_per_course = _continuous(series["n_sessions"])
        row = {"N (patients)": len(people), "N_courses": len(series), "N sessions total": len(visits),
               "avg sessions per course": _mean_sd(sessions_per_course),
               "BL/RUL": f"N={bl + rul}, {bl}/{rul}"}
        row["Response"], response_rows = _response_summary(series["response_type"])
        responses.extend({"group": group, **record} for record in response_rows)
        sf_values = series["es_sf"] if sf_sessions == "representative" else visits["es_sf"]
        variables = {"cgi_start": (series["cgi_start"], "courses"),
                     "cgi_end": (series["cgi_end"], "courses"),
                     "cgi_change": (series["cgi_change"], "courses"),
                     "age": (people["age"], "patients"),
                     "es_sf": (sf_values, f"courses (session {placement_session})" if sf_sessions == "representative" else "sessions")}
        for measure, (values, unit) in variables.items():
            statistics = _continuous(values)
            row[measure] = _mean_sd(statistics)
            details.append({"group": group, "measure": measure, "unit": unit, **statistics})
        details.append({"group": group, "measure": "sessions per course", "unit": "courses", **sessions_per_course})
        summary[group] = row
        counts = series["electrode_placement"].fillna("Missing").value_counts().to_dict()
        for placement in sorted(set(counts) | {"BL", "RUL"}):
            placements.append({"group": group, "placement": placement, "count": int(counts.get(placement, 0))})
    table = pd.DataFrame(summary).reindex(SUMMARY_ROWS)
    table.index.name = "Statistic"
    return {"summary": table, "details": pd.DataFrame(details),
            "placements": pd.DataFrame(placements), "responses": pd.DataFrame(responses)}


def plot_cgi(courses):
    """Draw each observed score, including singleton or constant distributions."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7.4, 5.2), layout="constrained")
    rng = np.random.default_rng(0)
    colors = ("#336B9E", "#C36D3B")
    for position, (column, color) in enumerate(zip(("cgi_start", "cgi_end"), colors), start=1):
        values = courses[column].dropna().to_numpy(dtype=float)
        # A KDE requires variation and at least two points. For degenerate
        # groups the scatter still represents every sample exactly.
        if len(values) > 1 and np.ptp(values) > 0:
            violin = axis.violinplot(values, positions=[position], widths=.7,
                                     showmeans=False, showmedians=True, showextrema=False)
            for body in violin["bodies"]:
                body.set_facecolor(color)
                body.set_edgecolor(color)
                body.set_alpha(.25)
            violin["cmedians"].set_color(color)
        if len(values):
            jitter = rng.uniform(-.13, .13, len(values))
            axis.scatter(position + jitter, values, color=color, s=30, alpha=.75,
                         edgecolors="white", linewidths=.5, zorder=3)
        else:
            axis.text(position, .5, "No observed scores", ha="center", va="center",
                      transform=axis.get_xaxis_transform(), color="#555555")
    axis.set_xticks([1, 2], [f"cgi_start\n(n={courses['cgi_start'].notna().sum()})",
                            f"cgi_end\n(n={courses['cgi_end'].notna().sum()})"])
    axis.set(xlim=(.5, 2.5), ylabel="CGI score", title="CGI at start and end of treatment")
    axis.yaxis.get_major_locator().set_params(integer=True)
    axis.grid(axis="y", alpha=.2)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    return figure


def plot_response_histogram(courses):
    """Stack male/female course counts in three response categories."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    categories = ("none", "partial", "full/complete")
    responses = courses["response_type"].replace({"full": "full/complete", "complete": "full/complete"})
    counts = {}
    for sex in ("Male", "Female"):
        selected = responses.loc[courses["sex"].eq(sex)]
        counts[sex] = np.array([int(selected.eq(category).sum()) for category in categories])
    male, female = counts["Male"], counts["Female"]
    total = male + female
    excluded = len(courses) - int(total.sum())

    figure, axis = plt.subplots(figsize=(7.4, 5.2), layout="constrained")
    positions = np.arange(len(categories))
    male_bars = axis.bar(positions, male, width=.65, label="Male", color="#1f77b4", zorder=3)
    female_bars = axis.bar(positions, female, bottom=male, width=.65, label="Female", color="#ff7f0e", zorder=3)
    axis.bar_label(male_bars, labels=[f"N={n}" if n else "" for n in male],
                   label_type="center", color="white", fontsize=11)
    axis.bar_label(female_bars, labels=[f"N={n}" if n else "" for n in female],
                   label_type="center", color="#172633", fontsize=11)
    labels = [f"{category.capitalize()}\nMale N={m} | Female N={f}"
              for category, m, f in zip(categories, male, female)]
    axis.set_xticks(positions, labels, fontsize=9)
    axis.set(ylabel="Number of courses", title="Response type by sex",
             ylim=(0, max(1, int(total.max())) * 1.2))
    axis.yaxis.set_major_locator(MaxNLocator(integer=True))
    axis.grid(True, alpha=.3)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="upper left", frameon=False)
    caption = "Counts represent treatment courses."
    if excluded:
        caption += f" Excluded {excluded} courses with missing/other response or sex labels."
    figure.supxlabel(caption, fontsize=8)
    return figure


def _write_excel(destination, title, tables, metadata):
    """Write the summary, numeric details, methods, and clinical figures."""
    from openpyxl.drawing.image import Image
    from openpyxl.styles import Alignment, Font, PatternFill

    methods = [
        {"Field": "Title", "Definition": title},
        {"Field": "Source", "Definition": metadata["clinical_path"]},
        {"Field": "Generated", "Definition": metadata["generated_at"]},
        {"Field": "Cohort", "Definition": metadata["cohort_rule"]},
        {"Field": "Source course rows", "Definition": metadata["input_course_rows"]},
        {"Field": "Selected course rows", "Definition": metadata["selected_course_rows"]},
        {"Field": "Duplicate course rows collapsed", "Definition": metadata["duplicate_course_rows_collapsed"]},
        *({"Field": f"Method {number}", "Definition": note}
          for number, note in enumerate(metadata["notes"], start=1)),
    ]
    with pd.ExcelWriter(destination / "clinical_report.xlsx", engine="openpyxl") as writer:
        tables["summary"].to_excel(writer, sheet_name="Summary", na_rep="N/A")
        tables["details"].to_excel(writer, sheet_name="Details", index=False)
        tables["placements"].to_excel(writer, sheet_name="Placements", index=False)
        tables["responses"].to_excel(writer, sheet_name="Responses", index=False)
        pd.DataFrame(methods).to_excel(writer, sheet_name="Methods", index=False)
        book = writer.book
        for sheet in book.worksheets:
            sheet.freeze_panes = "B2" if sheet.title == "Summary" else "A2"
            sheet.sheet_view.showGridLines = False
            sheet.row_dimensions[1].height = 26
            for cell in sheet[1]:
                cell.fill = PatternFill("solid", fgColor="234361")
                cell.font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
                cell.alignment = Alignment(vertical="center")
            for row in sheet.iter_rows(min_row=2):
                for cell in row:
                    if cell.data_type == "f":
                        cell.data_type = "s"
                    cell.font = Font(name="Calibri", size=11)
                    cell.alignment = Alignment(vertical="center", wrap_text=True)
                    if cell.row % 2 == 0:
                        cell.fill = PatternFill("solid", fgColor="EDF2F6")
                    if isinstance(cell.value, (int, float)):
                        cell.number_format = "0.00" if sheet.title == "Details" and cell.column in (6, 7) else "0"
                        if sheet.title == "Responses" and cell.column == 4:
                            cell.number_format = "0.0%"
                lines = max(str(cell.value or "").count("\n") + 1 for cell in row)
                sheet.row_dimensions[row[0].row].height = max(24, 15 * lines + 8)
            sheet.sheet_properties.pageSetUpPr.fitToPage = True
            sheet.page_setup.fitToWidth = 1
            sheet.page_setup.fitToHeight = 0
            sheet.print_title_rows = "1:1"

        summary = book["Summary"]
        summary.column_dimensions["A"].width = 30
        for column in ("B", "C", "D"):
            summary.column_dimensions[column].width = 25
        summary.print_area = f"A1:D{summary.max_row}"
        summary.sheet_properties.tabColor = "234361"
        for sheet_name, widths in {
            "Details": {"A": 14, "B": 24, "C": 26, "D": 12, "E": 12, "F": 20, "G": 20},
            "Placements": {"A": 14, "B": 24, "C": 12},
            "Responses": {"A": 14, "B": 24, "C": 12, "D": 16, "E": 18},
            "Methods": {"A": 34, "B": 110},
        }.items():
            sheet = book[sheet_name]
            for column, width in widths.items():
                sheet.column_dimensions[column].width = width
            sheet.auto_filter.ref = sheet.dimensions
        for row in book["Methods"].iter_rows(min_row=2):
            text = str(row[1].value or "")
            book["Methods"].row_dimensions[row[0].row].height = max(30, 15 * (len(text) // 95 + 1))
        figures = [
            ("CGI plot", "CGI at start and end of treatment", "cgi_violin.png",
             "Each point is an observed course score; bars show medians. Horizontal jitter separates overlapping samples."),
            ("Response plot", "Response type by sex", "response_histogram.png",
             "Course counts: Male (blue), Female (orange). Full and complete responses are combined."),
        ]
        for name, heading, filename, caption in figures:
            plot_sheet = book.create_sheet(name)
            plot_sheet.sheet_view.showGridLines = False
            plot_sheet["A1"] = heading
            plot_sheet["A1"].font = Font(name="Calibri", size=16, bold=True, color="234361")
            plot_sheet["A2"] = caption
            plot_sheet.column_dimensions["A"].width = 120
            image = Image(destination / filename)
            image.width, image.height = 888, 624
            plot_sheet.add_image(image, "A4")
            plot_sheet.sheet_properties.pageSetUpPr.fitToPage = True
            plot_sheet.page_setup.orientation = "landscape"
            plot_sheet.page_setup.fitToWidth = 1
            plot_sheet.page_setup.fitToHeight = 1


def build_report(clinical_path, output_dir, *, cohort="eligible", placement_session=2,
                 sf_sessions="representative", title="Clinical report"):
    """Build the Excel workbook and its reusable clinical figure exports."""
    destination = Path(output_dir).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(f"Output directory already exists: {destination}")
    participants, courses, sessions, metadata = load_clinical_data(
        clinical_path, cohort=cohort, placement_session=placement_session, sf_sessions=sf_sessions)
    tables = summarize(participants, courses, sessions, sf_sessions=sf_sessions, placement_session=placement_session)
    figure = plot_cgi(courses)
    import matplotlib.pyplot as plt
    response_figure = None
    try:
        response_figure = plot_response_histogram(courses)
        destination.mkdir(parents=True, exist_ok=False)
        figure.savefig(destination / "cgi_violin.png", dpi=200)
        figure.savefig(destination / "cgi_violin.svg")
        response_figure.savefig(destination / "response_histogram.png", dpi=200)
        response_figure.savefig(destination / "response_histogram.svg")
        metadata.update(title=title, generated_at=datetime.now(ZoneInfo("America/Chicago")).isoformat(timespec="seconds"),
                        output_directory=str(destination))
        _write_excel(destination, title, tables, metadata)
        metadata["artifacts"] = sorted([path.name for path in destination.iterdir()] + ["manifest.json"])
        metadata["status"] = "complete"
        (destination / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    finally:
        plt.close(figure)
        if response_figure is not None:
            plt.close(response_figure)
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--clinical-path", type=Path, required=True, help="CGI .xlsx workbook with Sheet1 and stimulus.")
    parser.add_argument("--output-dir", type=Path, help="New output directory; existing paths are never overwritten.")
    parser.add_argument("--cohort", choices=("eligible", "all"), default="eligible",
                        help="eligible: in_stim == True and batch_num > 0 (default); all: every course row.")
    parser.add_argument("--placement-session", type=int, default=2, help="Representative electrode-placement session (default: 2).")
    parser.add_argument("--sf-sessions", choices=("representative", "all"), default="representative",
                        help="es_sf uses the representative session per course (default), or all sessions.")
    parser.add_argument("--title", default="Clinical report")
    args = parser.parse_args(argv)
    if args.output_dir is None:
        stamp = datetime.now(ZoneInfo("America/Chicago")).strftime("%Y%m%d_%H%M%S_%f")
        args.output_dir = Path(__file__).resolve().parents[3] / "results" / "clinical_reports" / f"clinical_{stamp}"
    try:
        metadata = build_report(args.clinical_path, args.output_dir, cohort=args.cohort,
                                placement_session=args.placement_session, sf_sessions=args.sf_sessions, title=args.title)
    except (OSError, ValueError, KeyError, ImportError) as error:
        print(f"Clinical report: {error}", file=sys.stderr)
        return 2
    destination = Path(metadata["output_directory"])
    print(f"Excel report: {destination / 'clinical_report.xlsx'}")
    print(f"Participants: {metadata['n_participants']}; treatment courses: {metadata['n_courses']}; sessions: {metadata['n_sessions']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
