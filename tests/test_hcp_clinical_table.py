"""Clinical-series matching and saved-table checks for HCP ROI results."""

from __future__ import annotations

from collections import Counter
import contextlib
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings

import numpy as np
import pandas as pd

from simnibs_parcel_analysis.hcp_clinical import (
    CONFIGURATION_COLUMNS,
    build_clinical_tables,
    dataset_participants,
)
from simnibs_parcel_analysis.utils import loader
from simnibs_parcel_analysis.utils.prepare_session_file_table import AmbiguousMappingError


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "cli/postprocessing/hcp/prep_clinical_table.py"


def course(subject="subj-cat-901", series=1, **overrides):
    values = {
        "subjid": subject,
        "person_id": subject,
        "series_num": series,
        "in_stim": True,
        "batch_num": 1,
        "cgi_start": 6.0,
        "cgi_end": 3.0,
        "cgi_change": 3.0,
        "age": 60,
        "sex": "F",
        "dob": "1962-01-02",
        "notes": f"course {series}",
    }
    values.update(overrides)
    return values


def stimulation(subject="subj-cat-901", series=1, placement="BL", **overrides):
    values = {
        "subjid": subject,
        "person_id": subject,
        "series_num": series,
        "session_num": 2,
        "date": "2022-01-05",
        "electrode_placement": placement,
        "pulse_width_ms": 0.5,
        "frequency_hz": 20,
        "percent_charge": 50,
        "age": 59,
        "sex": "M",
        "dob": "1963-01-02",
        "notes": f"stimulus {series}",
    }
    values.update(overrides)
    return values


def simulation(subject="subj-cat-901-001", placement="BL", value=2.0, **overrides):
    values = {
        "results_root": "results",
        "asf": "asf_5",
        "dataset_root": "STU00225089",
        "model_type_dir": "skin_single",
        "subject_dir": subject,
        "electrode_configuration": placement,
        "threshold": 95,
        "sim_result": "20261202_120000",
        "step": "step_0",
        "step_result": "fsavg_overlays",
        "m2m_dir": f"/models/{subject}",
        "lh.V1": value,
        "rh.V1": value + 1,
    }
    values.update(overrides)
    parts = [str(values[name]) for name in (
        "asf", "dataset_root", "model_type_dir", "subject_dir",
        "electrode_configuration", "threshold", "sim_result", "step",
    )]
    values.setdefault("full_file_path", "/simulations/" + "/".join(parts) + "/tdcs_uq_gpc_fsavg.msh")
    return values


def single_table(courses=None, stimulus=None, qoi=None, **kwargs):
    tables = build_clinical_tables(
        pd.DataFrame([course()]) if courses is None else courses,
        pd.DataFrame([stimulation()]) if stimulus is None else stimulus,
        pd.DataFrame([simulation()]) if qoi is None else qoi,
        **kwargs,
    )
    if len(tables) != 1:
        raise AssertionError(f"Expected one configuration, got {len(tables)}")
    return next(iter(tables.values()))


class TestHcpClinicalTables(unittest.TestCase):
    def test_field_names_and_roi_labels_preserved_with_single_separators(self):
        for name in ("magnE_mean", "magnJ"):
            with self.subTest(field_name=name):
                table = single_table(field_name=name)
                self.assertEqual(table[f"{name}_lh.V1"].iloc[0], 2.0)
                self.assertEqual(table[f"{name}_rh.V1"].iloc[0], 3.0)
                self.assertEqual(table[f"{name}_scaled_lh.V1"].iloc[0], 1000.0)
                self.assertEqual(table[f"{name}_scaled_rh.V1"].iloc[0], 1500.0)
                self.assertEqual(table["field_name"].tolist(), [name])
                generated = [column for column in table if column.startswith(name + "_")]
                self.assertEqual(len(generated), 4)
                self.assertFalse(any("__" in column for column in generated))
                self.assertFalse(any(column.startswith("EF_") for column in table))

    def test_repeated_courses_share_raw_mesh_but_use_own_stimulation_factor(self):
        courses = pd.DataFrame([course(series=2), course(series=1)], index=[40, 8])
        stimulus = pd.DataFrame([
            stimulation(series=1),
            stimulation(series=2, percent_charge=100),
            stimulation(series=2, session_num=1, percent_charge=1),
        ], index=[9, 3, 12])
        original_courses = courses.copy(deep=True)
        original_stimulus = stimulus.copy(deep=True)
        table = single_table(courses, stimulus)
        self.assertEqual(table["series_num"].tolist(), [2, 1])
        self.assertEqual(table["full_file_path"].nunique(), 1)
        self.assertEqual(table["magnE_mean_lh.V1"].tolist(), [2.0, 2.0])
        self.assertEqual(table["ef_sf"].tolist(), [1000.0, 500.0])
        self.assertEqual(table["magnE_mean_scaled_lh.V1"].tolist(), [2000.0, 1000.0])
        self.assertEqual(table["notes_cgi"].tolist(), ["course 2", "course 1"])
        self.assertEqual(table["notes_stim"].tolist(), ["stimulus 2", "stimulus 1"])
        self.assertEqual(table["age"].tolist(), [60, 60])
        self.assertEqual(table["sex"].tolist(), ["F", "F"])
        self.assertEqual(table["dob"].tolist(), ["1962-01-02", "1962-01-02"])
        pd.testing.assert_frame_equal(courses, original_courses)
        pd.testing.assert_frame_equal(stimulus, original_stimulus)

    def test_roi_values_follow_subject_identity_not_input_row_position(self):
        courses = pd.DataFrame([course("subj-cat-902"), course("subj-cat-901")], index=[8, 2])
        stimulus = pd.DataFrame([stimulation("subj-cat-901"), stimulation("subj-cat-902")])
        qoi = pd.DataFrame([simulation(value=2), simulation("subj-cat-902-001", value=7)])
        table = single_table(courses, stimulus, qoi)
        self.assertEqual(table["person_id"].tolist(), ["subj-cat-902", "subj-cat-901"])
        self.assertEqual(table["magnE_mean_lh.V1"].tolist(), [7, 2])

    def test_every_configuration_dimension_remains_separate(self):
        changes = [{}, {"dataset_root": "STU00225089_synthsr"},
                   {"model_type_dir": "skin_double"}, {"step": "step_9"},
                   {"threshold": 80}, {"asf": "asf_7"}]
        qoi = pd.DataFrame([simulation(value=index + 1, **change)
                            for index, change in enumerate(changes)])
        tables = build_clinical_tables(pd.DataFrame([course()]), pd.DataFrame([stimulation()]), qoi)
        expected = {tuple(row[name] for name in CONFIGURATION_COLUMNS): row["lh.V1"]
                    for row in qoi.to_dict("records")}
        self.assertEqual(set(tables), set(expected))
        for configuration, table in tables.items():
            self.assertEqual(len(table), 1)
            self.assertEqual(table["magnE_mean_lh.V1"].iloc[0], expected[configuration])
            self.assertEqual(tuple(table[name].iloc[0] for name in CONFIGURATION_COLUMNS), configuration)

    def test_dataset_participants_uses_all_configurations_and_base_subject_ids(self):
        qoi = pd.DataFrame([
            simulation(),
            simulation("subj-cat-902-002", step="step_9"),
            simulation("subj-cat-901-003", dataset_root="STU00225089_synthsr"),
        ])
        self.assertEqual(dataset_participants(qoi), {
            "STU00225089": {"subj-cat-901", "subj-cat-902"},
            "STU00225089_synthsr": {"subj-cat-901"},
        })

    def test_disjoint_dataset_participants_do_not_populate_each_others_tables(self):
        courses = pd.DataFrame([course(), course("subj-cat-902"), course("subj-cat-999")])
        stimulus = pd.DataFrame([stimulation(), stimulation("subj-cat-902"), stimulation("subj-cat-999")])
        qoi = pd.DataFrame([
            simulation(),
            simulation("subj-cat-902-001", dataset_root="STU00225089_synthsr", value=7),
        ])
        tables = build_clinical_tables(courses, stimulus, qoi)
        self.assertEqual(len(tables), 2)
        expected = {"STU00225089": "subj-cat-901", "STU00225089_synthsr": "subj-cat-902"}
        for configuration, table in tables.items():
            dataset = configuration[CONFIGURATION_COLUMNS.index("dataset_root")]
            self.assertEqual(table["person_id"].tolist(), [expected[dataset]])
            self.assertEqual(table["simulation_match_status"].tolist(), ["matched"])

    def test_same_person_in_both_datasets_preserves_each_scan_and_mesh_provenance(self):
        qoi = pd.DataFrame([
            simulation(m2m_dir="/synthetic/original/m2m_subj-cat-901-001"),
            simulation("subj-cat-901-002", dataset_root="STU00225089_synthsr", value=7,
                       m2m_dir="/synthetic/synthsr/m2m_subj-cat-901-002"),
        ])
        tables = build_clinical_tables(pd.DataFrame([course()]), pd.DataFrame([stimulation()]), qoi)
        expected = {row["dataset_root"]: row for row in qoi.to_dict("records")}
        self.assertEqual(len(tables), 2)
        for configuration, table in tables.items():
            source = expected[configuration[CONFIGURATION_COLUMNS.index("dataset_root")]]
            self.assertEqual(table["person_id"].tolist(), ["subj-cat-901"])
            self.assertEqual(table["modeled_subjid"].tolist(), [source["subject_dir"]])
            self.assertEqual(table["full_file_path"].tolist(), [source["full_file_path"]])
            self.assertEqual(table["query_m2m_dir"].tolist(), [source["m2m_dir"]])
            self.assertEqual(table["magnE_mean_lh.V1"].tolist(), [source["lh.V1"]])

    def test_sparse_model_step_threshold_and_asf_keep_the_dataset_cohort(self):
        courses = pd.DataFrame([course(), course("subj-cat-902")])
        stimulus = pd.DataFrame([stimulation(), stimulation("subj-cat-902")])
        qoi = pd.DataFrame([
            simulation(),
            simulation("subj-cat-902-001", model_type_dir="skin_double"),
            simulation("subj-cat-902-001", step="step_9"),
            simulation("subj-cat-902-001", threshold=80),
            simulation("subj-cat-902-001", asf="asf_7"),
        ])
        tables = build_clinical_tables(courses, stimulus, qoi)
        self.assertEqual(len(tables), 5)
        for table in tables.values():
            self.assertEqual(table["person_id"].tolist(), ["subj-cat-901", "subj-cat-902"])
            self.assertEqual(Counter(table["simulation_match_status"]),
                             Counter({"matched": 1, "missing_simulation": 1}))

    def test_observed_configuration_without_eligible_participants_is_retained(self):
        qoi = pd.DataFrame([
            simulation(),
            simulation("subj-cat-902-001", dataset_root="STU00225089_synthsr"),
        ])
        tables = build_clinical_tables(pd.DataFrame([course()]), pd.DataFrame([stimulation()]), qoi)
        self.assertEqual(len(tables), 2)
        empty = next(table for configuration, table in tables.items()
                     if configuration[CONFIGURATION_COLUMNS.index("dataset_root")] == "STU00225089_synthsr")
        self.assertTrue(empty.empty)
        self.assertIn("magnE_mean_lh.V1", empty)
        self.assertIn("magnE_mean_scaled_lh.V1", empty)
        self.assertIn("simulation_match_status", empty)

    def test_wide_roi_results_do_not_emit_performance_warnings(self):
        row = simulation()
        row.update({f"lh.region{number}": float(number) for number in range(130)})
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always", pd.errors.PerformanceWarning)
            table = single_table(qoi=pd.DataFrame([row]))
        self.assertFalse([warning for warning in recorded
                          if issubclass(warning.category, pd.errors.PerformanceWarning)])
        self.assertEqual(table["magnE_mean_lh.region129"].tolist(), [129.0])
        self.assertEqual(table["magnE_mean_scaled_lh.region129"].tolist(), [64500.0])

    def test_missing_simulation_and_session_two_preserve_clinical_rows(self):
        courses = pd.DataFrame([
            course(), course("subj-cat-902"),
            course("subj-cat-903", cgi_end=np.nan, cgi_change=np.nan),
        ])
        stimulus = pd.DataFrame([
            stimulation(), stimulation("subj-cat-902"),
            stimulation("subj-cat-903", session_num=1),
        ])
        qoi = pd.DataFrame([
            simulation(), simulation("subj-cat-902-001", step="step_9"),
            simulation("subj-cat-903-001", step="step_9"),
        ])
        tables = build_clinical_tables(courses, stimulus, qoi)
        table = next(table for configuration, table in tables.items()
                     if configuration[CONFIGURATION_COLUMNS.index("step")] == "step_0")
        self.assertEqual(table["simulation_match_status"].tolist(),
                         ["matched", "missing_simulation", "missing_session2"])
        missing = table.loc[table["person_id"].ne("subj-cat-901")]
        self.assertTrue(missing["full_file_path"].isna().all())
        self.assertTrue(missing[["magnE_mean_lh.V1", "magnE_mean_scaled_lh.V1"]].isna().all(axis=None))
        self.assertTrue(missing["simulation_match_reason"].fillna("").str.len().gt(0).all())
        self.assertTrue(pd.isna(table.loc[table["person_id"].eq("subj-cat-903"), "cgi_end"].iloc[0]))

    def test_no_representative_sessions_still_produces_full_cohort(self):
        table = single_table(stimulus=pd.DataFrame([stimulation(session_num=1)]))
        self.assertEqual(table["simulation_match_status"].tolist(), ["missing_session2"])
        self.assertTrue(table["magnE_mean_lh.V1"].isna().all())

    def test_exact_placement_precedes_bilateral_fallback(self):
        for placement, alternate in (("BL", "BT"), ("BT", "BL")):
            with self.subTest(placement=placement):
                stimulus = pd.DataFrame([stimulation(placement=placement)])
                qoi = pd.DataFrame([simulation(placement=alternate, value=9),
                                    simulation(placement=placement, value=2)])
                exact = single_table(stimulus=stimulus, qoi=qoi)
                self.assertEqual(exact["simulation_match_status"].tolist(), ["matched"])
                self.assertEqual(exact["magnE_mean_lh.V1"].iloc[0], 2)
                fallback = single_table(stimulus=stimulus, qoi=qoi.iloc[:1])
                self.assertEqual(fallback["simulation_match_status"].tolist(), ["matched_bl_bt_fallback"])
                self.assertEqual(fallback["electrode_placement"].tolist(), [placement])
                self.assertEqual(fallback["simulation_electrode_placement"].tolist(), [alternate])
                self.assertEqual(fallback["magnE_mean_lh.V1"].iloc[0], 9)

    def test_fallback_does_not_switch_to_another_scan_after_exact_match(self):
        courses = pd.DataFrame([course(series=1), course(series=2)])
        stimulus = pd.DataFrame([stimulation(series=1, placement="RUL"),
                                 stimulation(series=2, placement="BT")])
        qoi = pd.DataFrame([simulation(placement="RUL"),
                            simulation("subj-cat-901-002", placement="BL", value=9)])
        table = single_table(courses, stimulus, qoi)
        self.assertEqual(table["simulation_match_status"].tolist(), ["matched", "missing_simulation"])
        self.assertTrue(pd.isna(table["magnE_mean_lh.V1"].iloc[1]))
        self.assertEqual(table["modeled_subjid"].tolist(), ["subj-cat-901-001"] * 2)

    def test_multiple_scans_require_explicit_mapping(self):
        qoi = pd.DataFrame([simulation(), simulation("subj-cat-901-002", value=9)])
        with self.assertRaises(ValueError):
            single_table(qoi=qoi)
        table = single_table(qoi=qoi, subject_scan_map={"subj-cat-901": "subj-cat-901-002"})
        self.assertEqual(table["modeled_subjid"].tolist(), ["subj-cat-901-002"])
        self.assertEqual(table["magnE_mean_lh.V1"].tolist(), [9])

    def test_clinical_scan_suffix_does_not_prevent_unique_inventory_scan_match(self):
        for participant, clinical_scan, modeled_scan in (
            ("subj-cat-028", "subj-cat-028-001", "subj-cat-028-002"),
            ("subj-cat-060", "subj-cat-060-003", "subj-cat-060-001"),
        ):
            with self.subTest(participant=participant):
                courses = pd.DataFrame([course(participant, subjid=clinical_scan)])
                stimulus = pd.DataFrame([stimulation(participant, subjid=clinical_scan)])
                source = simulation(modeled_scan)
                original_courses = courses.copy(deep=True)
                original_stimulus = stimulus.copy(deep=True)
                table = single_table(courses, stimulus, pd.DataFrame([source]))
                self.assertEqual(table["simulation_match_status"].tolist(), ["matched"])
                self.assertEqual(table["subjid_cgi"].tolist(), [clinical_scan])
                self.assertEqual(table["subjid_stim"].tolist(), [clinical_scan])
                self.assertEqual(table["person_id"].tolist(), [participant])
                self.assertEqual(table["modeled_subjid"].tolist(), [modeled_scan])
                self.assertEqual(table["full_file_path"].tolist(), [source["full_file_path"]])
                self.assertEqual(table["query_m2m_dir"].tolist(), [source["m2m_dir"]])
                self.assertEqual(table["magnE_mean_lh.V1"].tolist(), [2.0])
                pd.testing.assert_frame_equal(courses, original_courses)
                pd.testing.assert_frame_equal(stimulus, original_stimulus)

    def test_clinical_suffix_cannot_silently_choose_between_modeled_scans(self):
        courses = pd.DataFrame([course(subjid="subj-cat-901-001")])
        stimulus = pd.DataFrame([stimulation(subjid="subj-cat-901-001")])
        qoi = pd.DataFrame([simulation(), simulation("subj-cat-901-002", value=9)])
        with self.assertRaises(AmbiguousMappingError):
            single_table(courses, stimulus, qoi)
        table = single_table(courses, stimulus, qoi,
                             subject_scan_map={"subj-cat-901": "subj-cat-901-002"})
        self.assertEqual(table["modeled_subjid"].tolist(), ["subj-cat-901-002"])
        self.assertEqual(table["subjid_stim"].tolist(), ["subj-cat-901-001"])
        self.assertEqual(table["magnE_mean_lh.V1"].tolist(), [9])

    def test_different_clinical_scan_suffixes_share_unique_model_and_scale_own_courses(self):
        courses = pd.DataFrame([
            course(series=2, subjid="subj-cat-901-003"),
            course(series=1, subjid="subj-cat-901-001"),
        ])
        stimulus = pd.DataFrame([
            stimulation(series=1, subjid="subj-cat-901-002"),
            stimulation(series=2, subjid="subj-cat-901-004", percent_charge=100),
        ])
        source = simulation("subj-cat-901-005")
        table = single_table(courses, stimulus, pd.DataFrame([source]))
        self.assertEqual(table["series_num"].tolist(), [2, 1])
        self.assertEqual(table["subjid_cgi"].tolist(), ["subj-cat-901-003", "subj-cat-901-001"])
        self.assertEqual(table["subjid_stim"].tolist(), ["subj-cat-901-004", "subj-cat-901-002"])
        self.assertEqual(table["modeled_subjid"].tolist(), ["subj-cat-901-005"] * 2)
        self.assertEqual(table["full_file_path"].tolist(), [source["full_file_path"]] * 2)
        self.assertEqual(table["query_m2m_dir"].tolist(), [source["m2m_dir"]] * 2)
        self.assertEqual(table["magnE_mean_scaled_lh.V1"].tolist(), [2000.0, 1000.0])

    def test_inventory_scan_must_agree_with_mesh_and_m2m_paths(self):
        other_scan = simulation("subj-cat-901-002")
        conflicts = (
            {"full_file_path": other_scan["full_file_path"]},
            {"m2m_dir": other_scan["m2m_dir"]},
        )
        for conflict in conflicts:
            with self.subTest(conflict=conflict):
                with self.assertRaises(ValueError):
                    single_table(qoi=pd.DataFrame([simulation(**conflict)]))
        table = single_table(qoi=pd.DataFrame([simulation()]).drop(columns="m2m_dir"))
        self.assertEqual(table["simulation_match_status"].tolist(), ["matched"])

    def test_clinical_person_id_must_agree_with_subject_base(self):
        with self.assertRaises(ValueError):
            single_table(courses=pd.DataFrame([course(subjid="subj-cat-902-001")]))
        for invalid in (
            stimulation(subjid="subj-cat-902-001"),
            stimulation(person_id="subj-cat-902", subjid="subj-cat-901-001"),
        ):
            with self.subTest(stimulus=invalid):
                with self.assertRaises(ValueError):
                    single_table(stimulus=pd.DataFrame([invalid]))

    def test_modeled_ids_and_asset_scan_tokens_cannot_use_partial_suffix_matches(self):
        source = simulation()
        invalid_rows = (
            simulation("subj-cat-901-0012"),
            dict(source, full_file_path=source["full_file_path"].replace(
                "subj-cat-901-001", "subj-cat-901-0012")),
            dict(source, m2m_dir="/models/m2m_subj-cat-901-0012"),
        )
        for row in invalid_rows:
            with self.subTest(subject=row["subject_dir"], path=row["full_file_path"], m2m=row["m2m_dir"]):
                with self.assertRaises(ValueError):
                    single_table(qoi=pd.DataFrame([row]))

    def test_ambiguous_runs_and_fallback_scans_raise(self):
        inventories = [
            pd.DataFrame([simulation(), simulation(sim_result="20261202_130000")]),
            pd.DataFrame([simulation(placement="BT"),
                          simulation("subj-cat-901-002", placement="BT")]),
        ]
        for inventory in inventories:
            with self.subTest(paths=inventory["full_file_path"].tolist()):
                with self.assertRaises(ValueError):
                    single_table(qoi=inventory)

    def test_duplicate_course_or_representative_session_keys_raise(self):
        with self.assertRaises(ValueError):
            single_table(courses=pd.DataFrame([course(), course()]))
        with self.assertRaises(ValueError):
            single_table(stimulus=pd.DataFrame([stimulation(), stimulation()]))

    def test_duplicate_key_diagnostics_do_not_require_optional_date(self):
        with self.assertRaisesRegex(ValueError, "duplicate treatment-series keys"):
            single_table(courses=pd.DataFrame([course(), course()]))
        sessions = pd.DataFrame([stimulation(), stimulation()]).drop(columns="date")
        with self.assertRaisesRegex(ValueError, "duplicate treatment-series keys"):
            single_table(stimulus=sessions)

    def test_exact_duplicate_mesh_records_collapse_but_conflicts_raise(self):
        row = simulation()
        table = single_table(qoi=pd.DataFrame([row, row.copy()]))
        self.assertEqual(len(table), 1)
        for changes in ({"lh.V1": 20}, {"dataset_root": "STU00225089_synthsr"}):
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    single_table(qoi=pd.DataFrame([row, dict(row, **changes)]))

    def test_invalid_selected_stimulation_factors_raise(self):
        for column in ("pulse_width_ms", "frequency_hz", "percent_charge"):
            for value in (0, -1, np.nan, np.inf, "age"):
                with self.subTest(column=column, value=value):
                    with self.assertRaises((ValueError, TypeError)):
                        single_table(stimulus=pd.DataFrame([stimulation(**{column: value})]))

    def test_generated_columns_cannot_overwrite_clinical_values(self):
        with self.assertRaises(ValueError):
            single_table(courses=pd.DataFrame([course(magnE_mean_lh_V1=5)]).rename(
                columns={"magnE_mean_lh_V1": "magnE_mean_lh.V1"}))


class TestHcpClinicalCommand(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("hcp_clinical_command_for_tests", SCRIPT)
        cls.command = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.command)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="hcp clinical tables, ")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.qoi_path = self.root / "extracted results.csv"
        self.clinical_path = self.root / "clinical master.xlsx"
        self.output = self.root / "prepared tables"
        pd.DataFrame([
            simulation(),
            simulation("subj-cat-906-001", step="step_9", value=5),
            simulation("subj-cat-902-001", dataset_root="STU00225089_synthsr", value=7),
        ]).to_csv(self.qoi_path, index=False)
        courses = pd.DataFrame([
            course(), course("subj-cat-902"), course("subj-cat-906"), course("subj-cat-905"),
            course("subj-cat-903", in_stim=False),
            course("subj-cat-904", batch_num=0),
        ]).drop(columns=["person_id", "cgi_change"])
        stimulus = pd.DataFrame([
            stimulation(), stimulation("subj-cat-902"), stimulation("subj-cat-906"),
            stimulation("subj-cat-905"),
            stimulation("subj-cat-903"), stimulation("subj-cat-904"),
        ]).drop(columns="person_id")
        with pd.ExcelWriter(self.clinical_path, engine="openpyxl") as workbook:
            courses.to_excel(workbook, sheet_name="Sheet1", index=False)
            stimulus.to_excel(workbook, sheet_name="stimulus", index=False)

    def run_command(self, *, output=True, field="magnJ"):
        arguments = ["--qoi-path", str(self.qoi_path), "--clinical-path", str(self.clinical_path),
                     "--field-name", field]
        if output:
            arguments += ["--output-dir", str(self.output)]
        with contextlib.redirect_stdout(io.StringIO()):
            return self.command.main(arguments)

    def test_clinical_sheets_loaded_once_and_saved_tables_agree(self):
        with patch.object(loader.pd, "read_excel", wraps=pd.read_excel) as read_excel:
            self.assertEqual(self.run_command(), 0)
        self.assertEqual(Counter(call.kwargs["sheet_name"] for call in read_excel.call_args_list),
                         Counter({"Sheet1": 1, "stimulus": 1}))
        master = pd.read_csv(self.output / "magnJ_clinical_master.csv")
        paths = sorted((self.output / "configurations").glob("*.csv"))
        self.assertEqual(len(paths), 3)
        grouped = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
        keys = [*CONFIGURATION_COLUMNS, "person_id", "series_num"]
        pd.testing.assert_frame_equal(
            master.sort_values(keys).reset_index(drop=True),
            grouped.sort_values(keys).reset_index(drop=True),
            check_dtype=False,
        )
        self.assertEqual(set(master["person_id"]), {"subj-cat-901", "subj-cat-902", "subj-cat-906"})
        self.assertEqual(len(master), 5)
        self.assertEqual(set(master.loc[master["dataset_root"].eq("STU00225089"), "person_id"]),
                         {"subj-cat-901", "subj-cat-906"})
        self.assertEqual(set(master.loc[master["dataset_root"].eq("STU00225089_synthsr"), "person_id"]),
                         {"subj-cat-902"})
        self.assertIn("magnJ_lh.V1", master)
        self.assertIn("magnJ_scaled_lh.V1", master)
        self.assertFalse(any("__" in column for column in master))
        summary = pd.read_csv(self.output / "match_summary.csv")
        self.assertEqual(summary["total_series"].tolist(), [2, 2, 1])
        self.assertEqual(summary["matched"].tolist(), [1, 1, 1])
        self.assertEqual(summary["missing_simulation"].tolist(), [1, 1, 0])
        self.assertEqual(summary["matched_bl_bt_fallback"].sum(), 0)
        self.assertEqual(summary["missing_session2"].sum(), 0)
        self.assertEqual({self.output / relative for relative in summary["configuration_table"]}, set(paths))
        unassigned = pd.read_csv(self.output / "unassigned_clinical_series.csv")
        self.assertEqual(unassigned["person_id"].tolist(), ["subj-cat-905"])
        self.assertEqual(set(unassigned.columns), {*course(), "dataset_assignment_reason"})
        self.assertNotIn("dataset_root", unassigned)
        self.assertTrue(unassigned["dataset_assignment_reason"].fillna("").str.len().gt(0).all())

    def test_unassigned_report_is_written_when_no_series_are_unassigned(self):
        with pd.ExcelWriter(self.clinical_path, engine="openpyxl") as workbook:
            pd.DataFrame([course()]).drop(columns=["person_id", "cgi_change"]).to_excel(
                workbook, sheet_name="Sheet1", index=False)
            pd.DataFrame([stimulation()]).drop(columns="person_id").to_excel(
                workbook, sheet_name="stimulus", index=False)
        self.assertEqual(self.run_command(), 0)
        unassigned = pd.read_csv(self.output / "unassigned_clinical_series.csv")
        self.assertTrue(unassigned.empty)
        self.assertIn("dataset_assignment_reason", unassigned)
        self.assertNotIn("dataset_root", unassigned)
        summary = pd.read_csv(self.output / "match_summary.csv")
        empty = summary.loc[summary["dataset_root"].eq("STU00225089_synthsr")]
        self.assertEqual(empty["total_series"].tolist(), [0])
        path = self.output / empty["configuration_table"].iloc[0]
        self.assertTrue(pd.read_csv(path).empty)

    def test_existing_output_is_not_overwritten(self):
        self.assertEqual(self.run_command(), 0)
        master = self.output / "magnJ_clinical_master.csv"
        original = master.read_bytes()
        try:
            result = self.run_command()
        except (ValueError, FileExistsError, SystemExit):
            pass
        else:
            self.assertNotEqual(result, 0)
        self.assertEqual(master.read_bytes(), original)

    def test_matching_exception_propagates_unchanged_without_creating_output(self):
        error = ValueError("Synthetic matching failure must reach the caller")
        with patch.object(self.command, "build_clinical_tables", side_effect=error):
            with self.assertRaises(ValueError) as raised:
                self.run_command()
        self.assertIs(raised.exception, error)
        self.assertFalse(self.output.exists())

    def test_default_output_directories_are_unique(self):
        self.assertEqual(self.run_command(output=False), 0)
        self.assertEqual(self.run_command(output=False), 0)
        directories = [path for path in self.root.glob("clinical_*") if path.is_dir()]
        self.assertEqual(len(directories), 2)
        for directory in directories:
            self.assertTrue((directory / "magnJ_clinical_master.csv").is_file())


if __name__ == "__main__":
    unittest.main()
