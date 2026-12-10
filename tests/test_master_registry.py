"""Shared registry input validation before either analysis creates output."""

import csv
from pathlib import Path

import pytest

from _master_registry import load_master_registry, main


def master(path, statistic='mean', *, legacy=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['sample_id'] if legacy else ['sample_id', 'roi_statistic'])
        writer.writerow(['one'] if legacy else ['one', statistic])
    return path


def registry(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow(['atlas', 'roi_statistic', 'master_path'])
        writer.writerows(rows)
    return path


def test_relative_paths_quotes_and_order_are_preserved(tmp_path, capsys):
    first = master(tmp_path / 'files with spaces/first "quoted".csv', 'percentile_95')
    second = master(tmp_path / 'second.csv', legacy=True)
    source = registry(tmp_path / 'masters.tsv', [
        ['custom_atlas', 'percentile_95', str(first.relative_to(tmp_path))],
        ['another', 'mean', second.name],
    ])
    entries = load_master_registry(source)
    assert [row['analysis'] for row in entries] == ['custom_atlas_percentile_95', 'another_mean']
    assert [row['master_path'] for row in entries] == [str(first.resolve()), str(second.resolve())]
    assert main([str(source)]) == 0
    output = capsys.readouterr().out.splitlines()
    assert output[0].split('\t')[-1] == str(first.resolve())


@pytest.mark.parametrize('header', ['', 'atlas\tatlas\tmaster_path\n', 'atlas\tmaster_path\n'])
def test_missing_or_duplicate_registry_header_is_rejected(tmp_path, header):
    source = tmp_path / 'bad.tsv'
    source.write_text(header)
    with pytest.raises(ValueError):
        load_master_registry(source)


def test_duplicate_paths_and_derived_output_names_are_rejected(tmp_path):
    first = master(tmp_path / 'one.csv', 'c')
    second = master(tmp_path / 'two.csv', 'b__c')
    collision = registry(tmp_path / 'collision.tsv', [
        ['a__b', 'c', first], ['a', 'b__c', second],
    ])
    with pytest.raises(ValueError, match='Duplicate'):
        load_master_registry(collision)
    duplicate = registry(tmp_path / 'duplicate.tsv', [
        ['first', 'c', first], ['second', 'c', first],
    ])
    with pytest.raises(ValueError, match='Duplicate master path'):
        load_master_registry(duplicate)


def test_analysis_names_collapse_repeated_and_boundary_underscores(tmp_path):
    path = master(tmp_path / 'master.csv')
    source = registry(tmp_path / 'masters.tsv', [['hcp__parcel_', 'mean', path]])
    assert load_master_registry(source)[0]['analysis'] == 'hcp_parcel_mean'
    other = master(tmp_path / 'other.csv')
    registry(source, [['hcp__parcel_', 'mean', path], ['hcp_parcel', 'mean', other]])
    with pytest.raises(ValueError, match='Duplicate analysis name'):
        load_master_registry(source)


@pytest.mark.parametrize('label', ['../escape', 'atlas with spaces', 'first/second'])
def test_output_labels_must_be_filename_safe(tmp_path, label):
    source = registry(tmp_path / 'masters.tsv', [[label, 'mean', master(tmp_path / 'master.csv')]])
    with pytest.raises(ValueError, match='filename-safe'):
        load_master_registry(source)


def test_all_rows_are_validated_before_emitting_any_entries(tmp_path, capsys):
    first = master(tmp_path / 'valid.csv')
    wrong = master(tmp_path / 'wrong.csv', 'trimmean_5')
    source = registry(tmp_path / 'masters.tsv', [['a', 'mean', first], ['b', 'mean', wrong]])
    assert main([str(source)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ''
    assert 'roi_statistic mismatch' in captured.err


def test_legacy_nonmean_and_mixed_csv_descriptors_are_rejected(tmp_path):
    legacy = master(tmp_path / 'legacy.csv', legacy=True)
    source = registry(tmp_path / 'masters.tsv', [['a', 'percentile_95', legacy]])
    with pytest.raises(ValueError, match='only be registered as mean'):
        load_master_registry(source)
    mixed = master(tmp_path / 'mixed.csv')
    with mixed.open('a') as stream:
        stream.write('two,percentile_95\n')
    registry(source, [['a', 'mean', mixed]])
    with pytest.raises(ValueError, match='roi_statistic mismatch'):
        load_master_registry(source)


def test_empty_registry_and_empty_master_are_rejected(tmp_path):
    source = registry(tmp_path / 'masters.tsv', [])
    with pytest.raises(ValueError, match='no master rows'):
        load_master_registry(source)
    empty = tmp_path / 'empty.csv'
    empty.write_text('sample_id,roi_statistic\n')
    registry(source, [['a', 'mean', empty]])
    with pytest.raises(ValueError, match='no observations'):
        load_master_registry(source)
