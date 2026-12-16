"""Clinical reports preserve participant and course denominators."""

from __future__ import annotations

from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import openpyxl
import pandas as pd
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "cli/clinical/clinical_report.py"
WRAPPER = SCRIPT.with_suffix(".sh")
SUMMARY_ROWS = [
    "N (patients)", "N_courses", "N sessions total", "avg sessions per course",
    "BL/RUL", "cgi_start", "cgi_end", "cgi_change", "age", "es_sf", "Response",
]


@pytest.fixture(scope="module")
def report_module():
    spec = importlib.util.spec_from_file_location("clinical_report", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def course(subject="subj-cat-901", series=1, **overrides):
    row = {
        "subjid": subject, "series_num": series, "in_stim": True,
        "batch_num": 1, "date_start": "2024-01-01", "age": 60,
        "sex": "F", "cgi_start": 6, "cgi_end": 2, "response_type": "none",
    }
    return {**row, **overrides}


def session(subject="subj-cat-901", series=1, **overrides):
    row = {"subjid": subject, "series_num": series, "session_num": 2,
           "electrode_placement": "BL", "pulse_width_ms": .5,
           "frequency_hz": 20, "percent_charge": 10}
    return {**row, **overrides}


def workbook(path, courses, sessions):
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        pd.DataFrame(courses).to_excel(writer, sheet_name="Sheet1", index=False)
        pd.DataFrame(sessions).to_excel(writer, sheet_name="stimulus", index=False)
    return path


@pytest.fixture
def clinical_input(tmp_path):
    return workbook(tmp_path / "clinical.xlsx", [
        course("subj-cat-901-001", 1, age=40, sex=" m ",
               date_start="2024-02-01"),
        course("subj-cat-901-002", 2, age=30, sex="female", cgi_start=7,
               cgi_end=3, date_start="2024-01-01", response_type=" PARTIAL "),
        course("subj-cat-902", age=50, sex="m", cgi_start=5, cgi_end=None,
               response_type="Full"),
        course("subj-cat-903", in_stim=False),
        course("subj-cat-904", batch_num=0),
    ], [
        session("subj-cat-901", 1, session_num=1, electrode_placement="RUL"),
        session("subj-cat-901", 1, electrode_placement=" bt "),
        session("subj-cat-901-002", 2, session_num=1, frequency_hz=10),
        session("subj-cat-901-002", 2, electrode_placement="bl", frequency_hz=40),
        session("subj-cat-902", session_num=1, electrode_placement="RUL", frequency_hz=60),
    ])


def test_eligibility_units_earliest_demographics_and_placement(report_module, clinical_input):
    participants, courses, sessions, _ = report_module.load_clinical_data(clinical_input)
    tables = report_module.summarize(participants, courses, sessions)

    assert len(participants) == 2
    assert len(courses) == 3
    assert len(sessions) == 5
    assert sorted(participants["age"].tolist()) == [30, 50]
    assert set(participants["sex"]) == {"Male", "Female"}
    summary = tables["summary"]
    assert summary.index.tolist() == SUMMARY_ROWS
    assert summary.columns.tolist() == ["Male", "Female", "All"]
    assert summary.loc["N (patients)"].tolist() == [1, 1, 2]
    assert summary.loc["N_courses"].tolist() == [1, 2, 3]
    assert summary.loc["N sessions total"].tolist() == [1, 4, 5]
    assert summary.loc["avg sessions per course"].tolist() == [
        "1.00 ± N/A", "2.00 ± 0.00", "1.67 ± 0.58",
    ]
    assert summary.loc["BL/RUL", "All"] == "N=2, 2/0"
    assert summary.loc["cgi_change", "All"] == "4.00 ± 0.00"
    assert summary.loc["age", "All"] == "40.00 ± 14.14"
    assert summary.loc["Response", "All"] == (
        "None: 1(33.3%)\nPartial: 1(33.3%)\nFull: 1(33.3%)\nComplete: 0(0.0%)"
    )
    assert summary.loc["Response", "Female"] == (
        "None: 1(50.0%)\nPartial: 1(50.0%)\nFull: 0(0.0%)\nComplete: 0(0.0%)"
    )
    assert courses["n_sessions"].tolist() == [2, 2, 1]

    details = tables["details"].set_index(["group", "measure"])
    age = details.loc[("All", "age")]
    assert age["n"] == 2
    assert age["missing"] == 0
    assert age["mean"] == pytest.approx(40)
    assert age["sd"] == pytest.approx(np.std([30, 50], ddof=1))
    session_statistics = details.loc[("All", "sessions per course")]
    assert session_statistics["mean"] == pytest.approx(np.mean([2, 2, 1]))
    assert session_statistics["sd"] == pytest.approx(np.std([2, 2, 1], ddof=1))
    placement = tables["placements"].query("group == 'All' and count > 0").set_index("placement")["count"]
    assert placement.to_dict() == {"BL": 2, "Missing": 1}
    assert details.loc[("All", "cgi_start"), "n"] == 3
    assert details.loc[("All", "cgi_end"), "n"] == 2
    assert details.loc[("All", "cgi_end"), "missing"] == 1
    assert details.loc[("All", "cgi_end"), "mean"] == pytest.approx(2.5)


def test_all_cohort_and_alternate_session_are_explicit_options(report_module, clinical_input):
    participants, courses, _, _ = report_module.load_clinical_data(
        clinical_input, cohort="all", placement_session=1,
    )
    assert len(participants) == 4
    assert len(courses) == 5
    assert courses["electrode_placement"].dropna().tolist() == ["RUL", "BL", "RUL"]
    assert sorted(courses["n_sessions"].tolist()) == [0, 0, 1, 2, 2]


@pytest.mark.parametrize("column,value", [("age", "unknown"), ("cgi_end", np.inf)])
def test_invalid_numeric_values_fail_instead_of_disappearing(
    report_module, tmp_path, column, value,
):
    path = workbook(tmp_path / "invalid.xlsx", [course(**{column: value})], [session()])
    with pytest.raises(ValueError, match=column):
        report_module.load_clinical_data(path)


def test_exact_duplicates_collapse_but_conflicting_courses_fail(report_module, tmp_path):
    path = workbook(tmp_path / "duplicates.xlsx", [course(), course()], [session(), session()])
    participants, courses, sessions, _ = report_module.load_clinical_data(path)
    assert len(participants) == len(courses) == 1
    assert len(sessions) == 1
    assert courses.iloc[0]["n_sessions"] == 1

    path = workbook(tmp_path / "conflict.xlsx", [course(), course(cgi_end=4)], [session()])
    with pytest.raises(ValueError):
        report_module.load_clinical_data(path)


def test_equivalent_bt_bl_duplicates_normalize_before_conflict_check(report_module, tmp_path):
    path = workbook(tmp_path / "aliases.xlsx", [course()], [
        session(electrode_placement="BT"), session(electrode_placement=" bl "),
    ])
    _, courses, _, _ = report_module.load_clinical_data(path)
    assert courses["electrode_placement"].tolist() == ["BL"]

    path = workbook(tmp_path / "conflicting_sessions.xlsx", [course()], [
        session(electrode_placement="BT"), session(electrode_placement="RUL"),
    ])
    with pytest.raises(ValueError):
        report_module.load_clinical_data(path)


def test_es_sf_uses_representative_sessions_or_all_sessions(report_module, clinical_input):
    participants, courses, sessions, _ = report_module.load_clinical_data(clinical_input)
    representative = report_module.summarize(participants, courses, sessions)
    details = representative["details"].set_index(["group", "measure"])
    assert details.loc[("All", "es_sf"), "n"] == 2
    assert details.loc[("All", "es_sf"), "missing"] == 1
    assert details.loc[("All", "es_sf"), "mean"] == pytest.approx(150)
    assert details.loc[("All", "es_sf"), "sd"] == pytest.approx(np.std([100, 200], ddof=1))

    participants, courses, sessions, _ = report_module.load_clinical_data(clinical_input, sf_sessions="all")
    all_sessions = report_module.summarize(participants, courses, sessions, sf_sessions="all")
    details = all_sessions["details"].set_index(["group", "measure"])
    assert details.loc[("All", "es_sf"), "n"] == 5
    assert details.loc[("All", "es_sf"), "missing"] == 0
    assert details.loc[("All", "es_sf"), "mean"] == pytest.approx(150)
    assert details.loc[("All", "es_sf"), "sd"] == pytest.approx(100)


def test_es_sf_numeric_validation_is_limited_to_selected_scope(report_module, tmp_path):
    path = workbook(tmp_path / "scope.xlsx", [course()], [
        session(session_num=1, frequency_hz="placeholder"),
        session(percent_charge=None),
    ])
    participants, courses, sessions, _ = report_module.load_clinical_data(path)
    details = report_module.summarize(participants, courses, sessions)["details"].set_index(["group", "measure"])
    assert details.loc[("All", "es_sf"), "n"] == 0
    assert details.loc[("All", "es_sf"), "missing"] == 1
    with pytest.raises(ValueError, match="frequency_hz"):
        report_module.load_clinical_data(path, sf_sessions="all")


def test_scatter_preserves_every_observed_score(report_module, clinical_input):
    from matplotlib.collections import PathCollection
    import matplotlib.pyplot as plt

    _, courses, _, _ = report_module.load_clinical_data(clinical_input)
    figure = report_module.plot_cgi(courses)
    try:
        samples = [collection.get_offsets() for collection in figure.axes[0].collections
                   if isinstance(collection, PathCollection)]
        assert len(samples) == 2
        for offsets, measure in zip(samples, ("cgi_start", "cgi_end")):
            assert sorted(offsets[:, 1].tolist()) == sorted(courses[measure].dropna().tolist())
    finally:
        plt.close(figure)


def test_response_none_category_is_distinct_from_missing_with_all_course_denominator(
    report_module, tmp_path,
):
    # Response belongs to each course, including when a participant's later
    # course has a different outcome. "None" is a category, not an Excel NA.
    path = workbook(tmp_path / "responses.xlsx", [
        course(response_type="None"),
        course(series=2, response_type=" PARTIAL "),
        course("subj-cat-902", sex="M", response_type=""),
        course("subj-cat-903", sex="M", response_type="unclassified"),
    ], [session()])
    participants, courses, sessions, _ = report_module.load_clinical_data(path)
    tables = report_module.summarize(participants, courses, sessions)
    assert courses["response_type"].iloc[:2].tolist() == ["none", "partial"]
    assert pd.isna(courses["response_type"].iloc[2])
    assert tables["summary"].loc["Response", "All"] == (
        "None: 1(25.0%)\nPartial: 1(25.0%)\nFull: 0(0.0%)\nComplete: 0(0.0%)"
        "\nMissing: 1(25.0%)\nOther: 1(25.0%)"
    )
    numeric = tables["responses"].query("group == 'All'").set_index("response_type")
    assert numeric.index.tolist() == ["none", "partial", "full", "complete", "Missing", "Other"]
    assert numeric["count"].to_dict() == {
        "none": 1, "partial": 1, "full": 0, "complete": 0, "Missing": 1, "Other": 1,
    }
    assert numeric["total_courses"].eq(4).all()
    assert numeric["fraction"].sum() == pytest.approx(1)
    assert numeric.loc["none", "fraction"] == pytest.approx(.25)


def test_response_empty_group_and_conflicting_course_records(report_module, tmp_path):
    path = workbook(tmp_path / "female_only.xlsx", [course(response_type=" Complete ")], [session()])
    participants, courses, sessions, _ = report_module.load_clinical_data(path)
    tables = report_module.summarize(participants, courses, sessions)
    assert tables["summary"].loc["Response", "Male"] == (
        "None: 0(N/A)\nPartial: 0(N/A)\nFull: 0(N/A)\nComplete: 0(N/A)"
    )
    empty_group = tables["responses"].query("group == 'Male'")
    assert empty_group["count"].eq(0).all()
    assert empty_group["total_courses"].eq(0).all()
    assert empty_group["fraction"].isna().all()
    assert courses["response_type"].tolist() == ["complete"]

    path = workbook(tmp_path / "response_conflict.xlsx", [
        course(response_type="none"), course(response_type="full"),
    ], [session()])
    with pytest.raises(ValueError):
        report_module.load_clinical_data(path)


def test_response_histogram_merges_full_complete_and_stacks_course_counts(report_module):
    from matplotlib.colors import to_rgba
    import matplotlib.pyplot as plt

    courses = pd.DataFrame({
        "person_id": ["male_patient"] * 4 + ["female_patient"] * 4,
        "response_type": ["none", "partial", "full", "complete",
                          "none", "partial", "partial", "complete"],
        "sex": ["Male"] * 4 + ["Female"] * 4,
    })
    original = courses.copy(deep=True)
    figure = report_module.plot_response_histogram(courses)
    try:
        axis = figure.axes[0]
        male, female = axis.containers[:2]
        assert [bar.get_height() for bar in male] == [1, 1, 2]
        assert [bar.get_height() for bar in female] == [1, 2, 1]
        assert [bar.get_y() for bar in female] == [1, 1, 2]
        assert all(bar.get_facecolor()[:3] == to_rgba("#1f77b4")[:3] for bar in male)
        assert all(bar.get_facecolor()[:3] == to_rgba("#ff7f0e")[:3] for bar in female)
        labels = [label.get_text() for label in axis.get_xticklabels()]
        for label, category, male_n, female_n in zip(
            labels, ("None", "Partial", "Full/complete"), (1, 1, 2), (1, 2, 1),
        ):
            assert category in label
            assert f"Male N={male_n}" in label
            assert f"Female N={female_n}" in label
        assert any(line.get_visible() for line in axis.get_ygridlines())
        pd.testing.assert_frame_equal(courses, original)
    finally:
        plt.close(figure)


def test_response_histogram_reports_exclusions_and_handles_empty_data(report_module):
    from matplotlib.text import Text
    import matplotlib.pyplot as plt

    courses = pd.DataFrame({
        "response_type": [None, "unknown", "full", "none", "complete"],
        "sex": ["Male", "Male", None, "Other", "Female"],
    })
    figure = report_module.plot_response_histogram(courses)
    try:
        axis = figure.axes[0]
        assert [bar.get_height() for bar in axis.containers[0]] == [0, 0, 0]
        assert [bar.get_height() for bar in axis.containers[1]] == [0, 0, 1]
        texts = [item.get_text().lower() for item in figure.findobj(Text)]
        assert any("excluded" in text and "4" in text for text in texts)
    finally:
        plt.close(figure)

    empty = pd.DataFrame(columns=["response_type", "sex"])
    figure = report_module.plot_response_histogram(empty)
    try:
        axis = figure.axes[0]
        assert len(axis.get_xticklabels()) == 3
        assert [bar.get_height() for bar in axis.containers[0]] == [0, 0, 0]
        assert [bar.get_height() for bar in axis.containers[1]] == [0, 0, 0]
        assert all("Male N=0" in label.get_text() and "Female N=0" in label.get_text()
                   for label in axis.get_xticklabels())
    finally:
        plt.close(figure)


@pytest.mark.parametrize("scores", [[], [6], [6, 6]])
def test_missing_singleton_and_constant_cgi_generate_complete_report(
    report_module, tmp_path, scores,
):
    # An entirely missing measure, a singleton, and a constant measure cannot
    # all be passed directly through a standard Gaussian KDE.
    count = max(1, len(scores))
    rows = [course(f"subj-cat-{901 + index}", cgi_start=scores[index] if scores else None,
                   cgi_end=None) for index in range(count)]
    sessions = [session(row["subjid"]) for row in rows]
    source = workbook(tmp_path / "edge.xlsx", rows, sessions)
    before = sha256(source.read_bytes()).hexdigest()
    output = tmp_path / "report"
    report_module.build_report(source, output, title="Cohort <example>")

    expected = {
        "clinical_report.xlsx", "cgi_violin.png", "cgi_violin.svg", "manifest.json",
        "response_histogram.png", "response_histogram.svg",
    }
    assert expected == {path.name for path in output.iterdir()}
    assert (output / "cgi_violin.png").read_bytes().startswith(b"\x89PNG")
    saved = openpyxl.load_workbook(output / "clinical_report.xlsx")
    assert saved.sheetnames == [
        "Summary", "Details", "Placements", "Responses", "Methods", "CGI plot", "Response plot",
    ]
    summary = saved["Summary"]
    assert [cell.value for cell in summary[1]] == ["Statistic", "Male", "Female", "All"]
    assert [summary.cell(index, 1).value for index in range(2, len(SUMMARY_ROWS) + 2)] == SUMMARY_ROWS
    response_row = len(SUMMARY_ROWS) + 1
    assert summary.row_dimensions[response_row].height > (summary.row_dimensions[2].height or 15)
    assert f"$D${response_row}" in str(summary.print_area)
    numeric_fractions = [row[0] for row in saved["Responses"].iter_rows(min_row=2, min_col=4, max_col=4)
                         if isinstance(row[0].value, (float, int))]
    assert numeric_fractions
    assert all(cell.number_format == "0.0%" for cell in numeric_fractions)
    assert len(saved["CGI plot"]._images) == 1
    assert len(saved["Response plot"]._images) == 1
    saved.close()
    assert json.loads((output / "manifest.json").read_text())
    assert sha256(source.read_bytes()).hexdigest() == before

    with pytest.raises(FileExistsError):
        report_module.build_report(source, output)


def test_shell_wrapper_runs_from_another_directory(clinical_input, tmp_path):
    output = tmp_path / "cli report"
    environment = {
        **os.environ, "SIMNIBS_PYTHON": sys.executable,
        "MPLBACKEND": "Agg", "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
    }
    result = subprocess.run([
        "bash", str(WRAPPER), "--clinical-path", str(clinical_input),
        "--output-dir", str(output),
    ], cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stdout + result.stderr
    saved = openpyxl.load_workbook(output / "clinical_report.xlsx", read_only=True)
    assert [saved["Summary"].cell(5, column).value for column in range(2, 5)] == [
        "1.00 ± N/A", "2.00 ± 0.00", "1.67 ± 0.58",
    ]
    assert saved["Summary"]["D10"].value == "40.00 ± 14.14"
    assert saved["Summary"][f"D{len(SUMMARY_ROWS) + 1}"].value == (
        "None: 1(33.3%)\nPartial: 1(33.3%)\nFull: 1(33.3%)\nComplete: 0(0.0%)"
    )
    response_rows = list(saved["Responses"].iter_rows(min_row=2, values_only=True))
    all_none = next(row for row in response_rows if row[:2] == ("All", "none"))
    assert all_none[2] == 1
    assert all_none[3] == pytest.approx(1 / 3)
    assert all_none[4] == 3
    saved.close()
