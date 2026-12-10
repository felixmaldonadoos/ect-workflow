"""Clinical-series matching and saved-table checks for HCP ROI results."""

from __future__ import annotations

from collections import Counter
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import subprocess
import sys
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
        "brain_mean": 4.0,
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


def cortex_simulation(subject="subj-cat-901-001", placement="BL", value=2.0, **overrides):
    row = simulation(subject, placement, value, **overrides)
    row["lh.cortex_1"] = row.pop("lh.V1")
    row["rh.cortex_1"] = row.pop("rh.V1")
    row["roi_level"] = "cortex"
    return row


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
                self.assertEqual(table["roi_level"].tolist(), ["parcel"])
                generated = [column for column in table if column.startswith(name + "_")]
                self.assertEqual(len(generated), 5)
                self.assertEqual(table[f"{name}_brain_mean"].tolist(), [4.0])
                self.assertEqual(table["normalization_method"].tolist(), ["none"])
                self.assertEqual(table["normalization_column"].tolist(), [""])
                self.assertNotIn("query_brain_mean", table)
                self.assertFalse(any("__" in column for column in generated))
                self.assertFalse(any(column.startswith("EF_") for column in table))

    def test_cortex_values_keep_original_field_names_and_course_specific_scaling(self):
        courses = pd.DataFrame([course(series=2), course(series=1)])
        stimulus = pd.DataFrame([stimulation(series=1),
                                 stimulation(series=2, percent_charge=100)])
        qoi = pd.DataFrame([cortex_simulation()])
        original = qoi.copy(deep=True)

        table = single_table(courses, stimulus, qoi, field_name="magnJ")

        self.assertEqual(table["roi_level"].tolist(), ["cortex", "cortex"])
        self.assertEqual(table["series_num"].tolist(), [2, 1])
        self.assertEqual(table["magnJ_lh.cortex_1"].tolist(), [2.0, 2.0])
        self.assertEqual(table["magnJ_rh.cortex_1"].tolist(), [3.0, 3.0])
        self.assertEqual(table["magnJ_scaled_lh.cortex_1"].tolist(), [2000.0, 1000.0])
        self.assertEqual(table["magnJ_scaled_rh.cortex_1"].tolist(), [3000.0, 1500.0])
        self.assertEqual(table["full_file_path"].nunique(), 1)
        self.assertEqual(table["modeled_subjid"].tolist(), ["subj-cat-901-001"] * 2)
        self.assertFalse(any(column.endswith(".V1") for column in table))
        pd.testing.assert_frame_equal(qoi, original)

    def test_cortex_level_is_preserved_on_unmatched_clinical_rows(self):
        courses = pd.DataFrame([course(), course("subj-cat-902"), course("subj-cat-903")])
        stimulus = pd.DataFrame([stimulation(), stimulation("subj-cat-902"),
                                 stimulation("subj-cat-903", session_num=1)])
        qoi = pd.DataFrame([cortex_simulation(),
                            cortex_simulation("subj-cat-902-001", step="step_9"),
                            cortex_simulation("subj-cat-903-001", step="step_9")])

        tables = build_clinical_tables(courses, stimulus, qoi)

        table = next(table for key, table in tables.items()
                     if key[CONFIGURATION_COLUMNS.index("step")] == "step_0")
        self.assertEqual(table["roi_level"].tolist(), ["cortex"] * 3)
        self.assertEqual(table["simulation_match_status"].tolist(),
                         ["matched", "missing_simulation", "missing_session2"])
        self.assertTrue(table.loc[table["person_id"].ne("subj-cat-901"),
                                  ["magnE_mean_lh.cortex_1", "magnE_mean_scaled_lh.cortex_1"]]
                        .isna().all(axis=None))

    def test_mixed_levels_and_mismatched_identifiers_are_rejected(self):
        invalid_tables = [
            pd.DataFrame([simulation(roi_level="parcel"),
                          cortex_simulation("subj-cat-902-001")]),
            pd.DataFrame([simulation(roi_level="cortex")]),
            pd.DataFrame([cortex_simulation(roi_level="parcel")]).assign(roi_level="parcel"),
        ]
        for qoi in invalid_tables:
            with self.subTest(columns=qoi.columns.tolist()):
                with self.assertRaisesRegex(ValueError, "level|parcel|cortex"):
                    single_table(qoi=qoi)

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
        for normalization_column, divisor in ((None, 1.), ("magnE_mean_brain_mean", 4.)):
            with self.subTest(normalization_column=normalization_column):
                with warnings.catch_warnings(record=True) as recorded:
                    warnings.simplefilter("always", pd.errors.PerformanceWarning)
                    table = single_table(qoi=pd.DataFrame([row]),
                                         normalization_column=normalization_column)
                self.assertFalse([warning for warning in recorded
                                  if issubclass(warning.category, pd.errors.PerformanceWarning)])
                self.assertEqual(table["magnE_mean_lh.region129"].tolist(), [129. / divisor])
                self.assertEqual(table["magnE_mean_scaled_lh.region129"].tolist(), [64500. / divisor])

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
        for changes in ({"lh.V1": 20}, {"brain_mean": 8},
                        {"dataset_root": "STU00225089_synthsr"}):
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


class TestHcpClinicalNormalization(unittest.TestCase):
    def test_missing_brain_mean_requires_reextraction(self):
        qoi = pd.DataFrame([simulation()]).drop(columns="brain_mean")
        with self.assertRaisesRegex(ValueError, "brain_mean") as raised:
            single_table(qoi=qoi)
        self.assertIn("extract_roi_values.py", str(raised.exception))

    def test_brain_mean_requires_finite_real_values_but_can_be_signed_or_zero(self):
        for value in (np.nan, np.inf, -np.inf, "invalid", 1 + 2j):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "brain_mean"):
                    single_table(qoi=pd.DataFrame([simulation(brain_mean=value)]))
        for value in (0., -4., "4"):
            with self.subTest(value=value):
                table = single_table(qoi=pd.DataFrame([simulation(brain_mean=value)]))
                self.assertEqual(table["magnE_mean_brain_mean"].tolist(), [float(value)])

    def test_normalizes_parcels_and_cortex_before_course_specific_scaling(self):
        for factory, roi in ((simulation, "V1"), (cortex_simulation, "cortex_1")):
            with self.subTest(roi=roi):
                courses = pd.DataFrame([course(series=2), course(series=1)], index=[9, 3])
                stimulus = pd.DataFrame([stimulation(series=1),
                                         stimulation(series=2, percent_charge=100)])
                qoi = pd.DataFrame([factory()])
                originals = [table.copy(deep=True) for table in (courses, stimulus, qoi)]
                table = single_table(courses, stimulus, qoi,
                                     normalization_column="magnE_mean_brain_mean")
                self.assertEqual(table["series_num"].tolist(), [2, 1])
                self.assertEqual(table[f"magnE_mean_lh.{roi}"].tolist(), [.5, .5])
                self.assertEqual(table[f"magnE_mean_rh.{roi}"].tolist(), [.75, .75])
                self.assertEqual(table[f"magnE_mean_scaled_lh.{roi}"].tolist(), [500., 250.])
                self.assertEqual(table[f"magnE_mean_scaled_rh.{roi}"].tolist(), [750., 375.])
                self.assertEqual(table["magnE_mean_brain_mean"].tolist(), [4., 4.])
                self.assertEqual(table["ef_sf"].tolist(), [1000., 500.])
                self.assertEqual(table["normalization_method"].tolist(), ["divide"] * 2)
                self.assertEqual(table["normalization_column"].tolist(),
                                 ["magnE_mean_brain_mean"] * 2)
                self.assertNotIn("query_brain_mean", table)
                for original, current in zip(originals, (courses, stimulus, qoi)):
                    pd.testing.assert_frame_equal(current, original)

    def test_brain_mean_and_division_follow_mesh_identity_within_each_configuration(self):
        courses = pd.DataFrame([course("subj-cat-902"), course()])
        stimulus = pd.DataFrame([stimulation(), stimulation("subj-cat-902")])
        qoi = pd.DataFrame([
            simulation(value=2, brain_mean=4),
            simulation("subj-cat-902-001", value=10, brain_mean=2),
            simulation("subj-cat-902-001", step="step_9", value=20, brain_mean=5),
            simulation(step="step_9", value=9, brain_mean=3),
        ])
        tables = build_clinical_tables(courses, stimulus, qoi,
                                       normalization_column="magnE_mean_brain_mean")
        for configuration, table in tables.items():
            step = configuration[CONFIGURATION_COLUMNS.index("step")]
            expected = ([2., 4.], [5., .5]) if step == "step_0" else ([5., 3.], [4., 3.])
            self.assertEqual(table["person_id"].tolist(), ["subj-cat-902", "subj-cat-901"])
            self.assertEqual(table["magnE_mean_brain_mean"].tolist(), expected[0])
            self.assertEqual(table["magnE_mean_lh.V1"].tolist(), expected[1])

    def test_clinical_divisors_use_final_suffix_names_and_preserve_source_values(self):
        courses = pd.DataFrame([course(divisor="4")])
        stimulus = pd.DataFrame([stimulation(divisor=2.)])
        for column, expected in (("divisor_cgi", .5), ("divisor_stim", 1.)):
            with self.subTest(column=column):
                table = single_table(courses, stimulus, normalization_column=column)
                self.assertEqual(table["magnE_mean_lh.V1"].tolist(), [expected])
                self.assertEqual(table["divisor_cgi"].tolist(), ["4"])
                self.assertEqual(table["divisor_stim"].tolist(), [2.])
                self.assertEqual(table["magnE_mean_brain_mean"].tolist(), [4.])

    def test_divisor_name_must_identify_an_available_non_roi_column(self):
        for column in ("missing", "magnE_mean_lh.V1", "magnE_mean_scaled_lh.V1"):
            with self.subTest(column=column):
                expected = "missing" if column == "missing" else "non-ROI"
                with self.assertRaisesRegex(ValueError, expected):
                    single_table(normalization_column=column)

    def test_invalid_matched_divisors_identify_configuration_and_series(self):
        for value in (None, np.nan, 0, -1, np.inf, -np.inf, "invalid", 1 + 2j):
            with self.subTest(value=value):
                with self.assertRaises(ValueError) as raised:
                    single_table(courses=pd.DataFrame([course(divisor=value)]),
                                 normalization_column="divisor")
                message = str(raised.exception)
                for detail in ("divisor", "subj-cat-901", "series_num", "step_0"):
                    self.assertIn(detail, message)

    def test_invalid_divisors_on_unmatched_rows_preserve_missing_features(self):
        courses = pd.DataFrame([course(divisor=4.), course("subj-cat-902", divisor="invalid"),
                                course("subj-cat-903", divisor=np.nan)])
        stimulus = pd.DataFrame([stimulation(), stimulation("subj-cat-902", placement="RUL"),
                                 stimulation("subj-cat-903", session_num=1)])
        qoi = pd.DataFrame([simulation(), simulation("subj-cat-902-001"),
                            simulation("subj-cat-903-001")])
        table = single_table(courses, stimulus, qoi, normalization_column="divisor")
        self.assertEqual(table["simulation_match_status"].tolist(),
                         ["matched", "missing_simulation", "missing_session2"])
        self.assertEqual(table["magnE_mean_lh.V1"].iloc[0], .5)
        self.assertTrue(table.loc[table["person_id"].ne("subj-cat-901"),
                                  ["magnE_mean_lh.V1", "magnE_mean_scaled_lh.V1",
                                   "magnE_mean_brain_mean"]].isna().all(axis=None))
        self.assertTrue(table["normalization_method"].eq("divide").all())

    def test_normalization_and_scaling_overflow_raise(self):
        for value, divisor, expected in ((1e308, .01, "[Nn]ormaliz"),
                                         (1e305, .1, "[Ss]caled")):
            with self.subTest(stage=expected):
                with self.assertRaisesRegex(ValueError, expected):
                    single_table(qoi=pd.DataFrame([simulation(value=value, brain_mean=divisor)]),
                                 normalization_column="magnE_mean_brain_mean")

    def test_global_and_normalization_metadata_cannot_overwrite_clinical_values(self):
        for column in ("magnE_mean_brain_mean", "normalization_method", "normalization_column"):
            with self.subTest(column=column):
                with self.assertRaisesRegex(ValueError, "conflict"):
                    single_table(courses=pd.DataFrame([course(**{column: "existing"})]))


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

    def run_command(self, *, output=True, field="magnJ", normalization_column=None,
                    region_labels=None):
        arguments = ["--qoi-path", str(self.qoi_path), "--clinical-path", str(self.clinical_path),
                     "--field-name", field]
        if output:
            arguments += ["--output-dir", str(self.output)]
        if normalization_column is not None:
            arguments += ["--normalization-column", normalization_column]
        if region_labels is not None:
            arguments += ["--region-labels", str(region_labels)]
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
        self.assertIn("magnJ_brain_mean", master)
        self.assertTrue(master["normalization_method"].eq("none").all())
        self.assertTrue(master["normalization_column"].isna().all())
        self.assertFalse(any("__" in column for column in master))
        summary = pd.read_csv(self.output / "match_summary.csv")
        self.assertEqual(summary["total_series"].tolist(), [2, 2, 1])
        self.assertEqual(summary["matched"].tolist(), [1, 1, 1])
        self.assertEqual(summary["missing_simulation"].tolist(), [1, 1, 0])
        self.assertEqual(summary["matched_bl_bt_fallback"].sum(), 0)
        self.assertEqual(summary["missing_session2"].sum(), 0)
        self.assertTrue(summary["normalization_method"].eq("none").all())
        self.assertTrue(summary["normalization_column"].isna().all())
        self.assertEqual({self.output / relative for relative in summary["configuration_table"]}, set(paths))
        unassigned = pd.read_csv(self.output / "unassigned_clinical_series.csv")
        self.assertEqual(unassigned["person_id"].tolist(), ["subj-cat-905"])
        self.assertEqual(set(unassigned.columns), {*course(), "dataset_assignment_reason"})
        self.assertNotIn("dataset_root", unassigned)
        self.assertTrue(unassigned["dataset_assignment_reason"].fillna("").str.len().gt(0).all())

    def test_roi_labels_name_individual_features_and_exclude_unknown_and_scaled(self):
        qoi = pd.read_csv(self.qoi_path)
        qoi["lh.???"] = -4.
        qoi["rh.???"] = -8.
        qoi.to_csv(self.qoi_path, index=False)

        self.assertEqual(self.run_command(), 0)

        labels = pd.read_csv(self.output / "roi_labels.csv", dtype=str, keep_default_na=False)
        self.assertEqual(labels.columns[:6].tolist(),
                         ["x", "roi_org", "roi", "hemi", "roi_level", "roi_name"])
        self.assertEqual(labels["x"].tolist(), ["magnJ_lh.V1", "magnJ_rh.V1"])
        self.assertEqual(labels["roi_org"].tolist(), ["lh.V1", "rh.V1"])
        self.assertEqual(labels["roi"].tolist(), ["V1", "V1"])
        self.assertEqual(labels["hemi"].tolist(), ["LH", "RH"])
        self.assertEqual(labels["roi_level"].tolist(), ["parcel", "parcel"])
        self.assertEqual(labels["roi_name"].tolist(),
                         ["Primary_Visual_Cortex_L", "Primary_Visual_Cortex_R"])
        self.assertEqual(labels["LR"].tolist(), ["L", "R"])
        self.assertEqual(labels["regionID"].tolist(), ["1", "201"])
        master = pd.read_csv(self.output / "magnJ_clinical_master.csv")
        matched = master["simulation_match_status"].eq("matched")
        self.assertEqual(master.loc[matched, "magnJ_lh.V1"].tolist(), [2., 5., 7.])
        self.assertEqual(master.loc[matched, "magnJ_scaled_lh.V1"].tolist(), [1000., 2500., 3500.])
        self.assertEqual(master.loc[matched, "magnJ_lh.???"].tolist(), [-4.] * 3)

    def test_all_360_parcel_headers_have_labels_including_empty_clinical_cohorts(self):
        atlas = pd.read_csv(REPO_ROOT / "atlases/hcp/HCP-MMP1_UniqueRegionList.csv",
                            dtype=str, keep_default_na=False)
        self.assertEqual(len(atlas), 360)
        roi_ids = [f"{'lh' if side == 'L' else 'rh'}.{region}"
                   for side, region in zip(atlas["LR"], atlas["region"])]
        raw_columns = [f"magnJ_{roi}" for roi in roi_ids]
        for empty in (False, True):
            with self.subTest(empty=empty):
                self.output = self.root / f"full parcel table {empty}"
                source = simulation("subj-cat-999-001" if empty else "subj-cat-901-001")
                for column in ("lh.V1", "rh.V1"):
                    source.pop(column)
                source.update({roi: float(index + 1) for index, roi in enumerate(roi_ids)})
                source.update({"lh.???": 0., "rh.???": 0.})
                pd.DataFrame([source]).to_csv(self.qoi_path, index=False)

                self.assertEqual(self.run_command(normalization_column="magnJ_brain_mean"), 0)

                labels = pd.read_csv(self.output / "roi_labels.csv", dtype=str, keep_default_na=False)
                self.assertEqual(len(labels), 360)
                self.assertEqual(labels["x"].tolist(), raw_columns)
                self.assertEqual(labels["roi_org"].tolist(), roi_ids)
                self.assertEqual(labels["roi_name"].tolist(), atlas["regionLongName"].tolist())
                for column in ("Lobe", "cortex", "Cortex_ID", "regionID"):
                    self.assertEqual(labels[column].tolist(), atlas[column].tolist())
                master = pd.read_csv(self.output / "magnJ_clinical_master.csv")
                self.assertEqual(master.empty, empty)
                self.assertTrue(set(raw_columns).issubset(master.columns))
                if not empty:
                    np.testing.assert_allclose(master[raw_columns].iloc[0].to_numpy(float),
                                               np.arange(1., 361.) / 4.)
                    scaled_columns = [f"magnJ_scaled_{roi}" for roi in roi_ids]
                    np.testing.assert_allclose(master[scaled_columns].iloc[0].to_numpy(float),
                                               np.arange(1., 361.) / 4. * 500.)

    def test_roi_label_alias_preserves_feature_identifiers(self):
        qoi = pd.read_csv(self.qoi_path).rename(columns={"lh.V1": "lh.7PL", "rh.V1": "rh.7PL"})
        qoi.to_csv(self.qoi_path, index=False)

        self.assertEqual(self.run_command(), 0)

        labels = pd.read_csv(self.output / "roi_labels.csv", dtype=str)
        self.assertEqual(labels["x"].tolist(), ["magnJ_lh.7PL", "magnJ_rh.7PL"])
        self.assertEqual(labels["roi_org"].tolist(), ["lh.7PL", "rh.7PL"])
        self.assertEqual(labels["roi"].tolist(), ["7PL", "7PL"])
        self.assertEqual(labels["region"].tolist(), ["7Pl", "7Pl"])
        self.assertEqual(labels["roi_name"].tolist(), ["Lateral_Area_7P_L", "Lateral_Area_7P_R"])
        master = pd.read_csv(self.output / "magnJ_clinical_master.csv")
        self.assertIn("magnJ_lh.7PL", master)
        self.assertNotIn("magnJ_lh.7Pl", master)

    def test_roi_label_lookup_failure_creates_no_output(self):
        qoi = pd.read_csv(self.qoi_path).rename(columns={"lh.V1": "lh.Unknown_Region"})
        qoi.to_csv(self.qoi_path, index=False)
        with self.assertRaisesRegex(ValueError, "No parcel ROI label lookup"):
            self.run_command()
        self.assertFalse(self.output.exists())

    def test_region_labels_cli_overrides_environment_source(self):
        custom = self.root / "custom atlas labels.csv"
        pd.DataFrame({"region": ["V1", "V1"], "LR": ["L", "R"],
                      "regionLongName": ["Custom visual left", "Custom visual right"],
                      "Lobe": ["Custom", "Custom"]}).to_csv(custom, index=False)
        with patch.dict(os.environ, {"HCP_REGION_LABELS_PATH": str(self.root / "missing.csv")}):
            self.assertEqual(self.run_command(region_labels=custom), 0)
        labels = pd.read_csv(self.output / "roi_labels.csv", dtype=str)
        self.assertEqual(labels["roi_name"].tolist(), ["Custom visual left", "Custom visual right"])
        self.assertEqual(labels["Lobe"].tolist(), ["Custom", "Custom"])

    def test_region_labels_environment_source_is_used_without_cli_override(self):
        custom = self.root / "environment atlas labels.csv"
        pd.DataFrame({"region": ["V1", "V1"], "LR": ["L", "R"],
                      "regionLongName": ["Environment left", "Environment right"]}).to_csv(custom, index=False)
        with patch.dict(os.environ, {"HCP_REGION_LABELS_PATH": str(custom)}):
            self.assertEqual(self.run_command(), 0)
        labels = pd.read_csv(self.output / "roi_labels.csv", dtype=str)
        self.assertEqual(labels["roi_name"].tolist(), ["Environment left", "Environment right"])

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

    def test_normalized_master_configuration_tables_and_summaries_agree(self):
        self.assertEqual(self.run_command(normalization_column="magnJ_brain_mean"), 0)
        master = pd.read_csv(self.output / "magnJ_clinical_master.csv")
        summary = pd.read_csv(self.output / "match_summary.csv")
        for table in (master, summary):
            self.assertTrue(table["normalization_method"].eq("divide").all())
            self.assertTrue(table["normalization_column"].eq("magnJ_brain_mean").all())
        matched = master["simulation_match_status"].eq("matched")
        self.assertEqual(master.loc[matched, "magnJ_brain_mean"].tolist(), [4.] * 3)
        self.assertEqual(master.loc[matched, "magnJ_lh.V1"].tolist(), [.5, 1.25, 1.75])
        self.assertEqual(master.loc[matched, "magnJ_scaled_lh.V1"].tolist(), [250., 625., 875.])
        grouped = pd.concat([pd.read_csv(self.output / relative)
                             for relative in summary["configuration_table"]], ignore_index=True)
        pd.testing.assert_frame_equal(master, grouped, check_dtype=False)

    def test_empty_configuration_summary_records_requested_normalization(self):
        pd.DataFrame([cortex_simulation("subj-cat-999-001")]).to_csv(self.qoi_path, index=False)
        self.assertEqual(self.run_command(field="magnE_mean",
                                         normalization_column="magnE_mean_brain_mean"), 0)
        master = pd.read_csv(self.output / "magnE_mean_cortex_clinical_master.csv")
        self.assertTrue(master.empty)
        self.assertIn("magnE_mean_brain_mean", master)
        self.assertIn("normalization_method", master)
        self.assertIn("normalization_column", master)
        summary = pd.read_csv(self.output / "match_summary.csv")
        self.assertEqual(summary["total_series"].tolist(), [0])
        self.assertEqual(summary["normalization_method"].tolist(), ["divide"])
        self.assertEqual(summary["normalization_column"].tolist(), ["magnE_mean_brain_mean"])

    def test_missing_brain_mean_and_bad_divisors_fail_before_output_creation(self):
        original = pd.read_csv(self.qoi_path)
        cases = [(original.drop(columns="brain_mean"), None, "brain_mean"),
                 (original.assign(brain_mean=0.), "magnJ_brain_mean", "magnJ_brain_mean"),
                 (original, "missing_column", "missing_column")]
        for qoi, normalization_column, expected in cases:
            with self.subTest(normalization_column=normalization_column):
                qoi.to_csv(self.qoi_path, index=False)
                with self.assertRaisesRegex(ValueError, expected):
                    self.run_command(normalization_column=normalization_column)
                self.assertFalse(self.output.exists())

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

    def test_cortex_command_uses_distinct_master_filename_and_level_metadata(self):
        qoi = pd.read_csv(self.qoi_path).rename(columns={"lh.V1": "lh.cortex_1",
                                                       "rh.V1": "rh.cortex_1"})
        qoi["roi_level"] = "cortex"
        qoi.to_csv(self.qoi_path, index=False)

        self.assertEqual(self.run_command(field="magnE_mean"), 0)

        master = pd.read_csv(self.output / "magnE_mean_cortex_clinical_master.csv")
        self.assertTrue(master["roi_level"].eq("cortex").all())
        self.assertIn("magnE_mean_lh.cortex_1", master)
        self.assertIn("magnE_mean_scaled_lh.cortex_1", master)
        self.assertFalse((self.output / "magnE_mean_clinical_master.csv").exists())
        summary = pd.read_csv(self.output / "match_summary.csv")
        self.assertTrue(summary["roi_level"].eq("cortex").all())
        for relative in summary["configuration_table"]:
            self.assertTrue(pd.read_csv(self.output / relative)["roi_level"].eq("cortex").all())
        labels = pd.read_csv(self.output / "roi_labels.csv", dtype=str)
        self.assertEqual(labels["x"].tolist(), ["magnE_mean_lh.cortex_1", "magnE_mean_rh.cortex_1"])
        self.assertEqual(labels["roi_org"].tolist(), ["lh.cortex_1", "rh.cortex_1"])
        self.assertEqual(labels["roi_level"].tolist(), ["cortex", "cortex"])
        self.assertEqual(labels["roi_name"].tolist(), ["Primary_Visual_L", "Primary_Visual_R"])
        self.assertIn("member_regions", labels)

    def test_all_empty_cortex_cohort_keeps_cortex_master_name_and_headers(self):
        pd.DataFrame([cortex_simulation("subj-cat-999-001")]).to_csv(self.qoi_path, index=False)

        self.assertEqual(self.run_command(field="magnE_mean"), 0)

        master = pd.read_csv(self.output / "magnE_mean_cortex_clinical_master.csv")
        self.assertTrue(master.empty)
        self.assertIn("roi_level", master)
        self.assertIn("magnE_mean_lh.cortex_1", master)
        self.assertFalse((self.output / "magnE_mean_clinical_master.csv").exists())
        summary = pd.read_csv(self.output / "match_summary.csv")
        self.assertTrue(summary["roi_level"].eq("cortex").all())
        self.assertTrue(summary["total_series"].eq(0).all())
        labels = pd.read_csv(self.output / "roi_labels.csv", dtype=str)
        self.assertEqual(labels["x"].tolist(), ["magnE_mean_lh.cortex_1", "magnE_mean_rh.cortex_1"])
        self.assertEqual(labels["roi_level"].tolist(), ["cortex", "cortex"])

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


def test_clinical_bash_forwards_explicit_paths_from_another_directory(tmp_path):
    capture = tmp_path / "arguments.txt"
    interpreter = tmp_path / "stub interpreter"
    interpreter.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "$HCP_TEST_CAPTURE"\n')
    interpreter.chmod(0o755)
    environment = {key: value for key, value in os.environ.items() if not key.startswith("HCP_")}
    environment.update(SIMNIBS_PYTHON=str(interpreter), HCP_TEST_CAPTURE=str(capture),
                       HCP_QOI_PATH=str(tmp_path / "default qoi.csv"),
                       HCP_CLINICAL_PATH=str(tmp_path / "default clinical.xlsx"),
                       HCP_NORMALIZATION_COLUMN="clinical divisor",
                       HCP_SUBJECT_SCAN_MAP="")
    qoi = str(tmp_path / "explicit input directory/cortex values.csv")
    clinical = str(tmp_path / "explicit clinical directory/course data.xlsx")
    arguments = ["--qoi-path", qoi, "--clinical-path", clinical, "--field-name", "magnJ",
                 "--normalization-column", "magnJ_brain_mean"]

    completed = subprocess.run(
        ["bash", str(SCRIPT.with_suffix(".sh")), *arguments], cwd=tmp_path,
        env=environment, capture_output=True, text=True, timeout=60,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    forwarded = capture.read_text().splitlines()
    runner_index = next(index for index, value in enumerate(forwarded)
                        if value.endswith("prep_clinical_table.py"))
    assert Path(forwarded[runner_index]).is_absolute()
    assert Path(forwarded[runner_index]).resolve() == SCRIPT.resolve()
    assert forwarded[-len(arguments):] == arguments
    defaults = forwarded[runner_index + 1:-len(arguments)]
    assert defaults[defaults.index("--normalization-column") + 1] == "clinical divisor"


if __name__ == "__main__":
    unittest.main()
