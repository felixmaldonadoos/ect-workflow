"""Provenance for the one-time November ROI-support evaluation.

The analysis job stages this file as evaluation/freeze_provenance.py.
File hashes are required; Git metadata is optional on compute nodes.
"""
import csv
import hashlib
import json
import platform
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get('YEO_REPO_ROOT', '/gpfs/projects/p32903/Alex2/ect-workflow')).resolve()
BASELINE = HERE.parents[1] / 'mni_yeo2011_no_brainmask'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def capture_git_metadata():
    commands = {
        'patch': ('diff', '--binary'),
        'status': ('status', '--short', '--branch'),
        'branch': ('branch', '--show-current'),
        'head': ('rev-parse', 'HEAD'),
    }
    try:
        outputs = {
            name: subprocess.check_output(
                ['git', '-C', str(REPO), *args], text=True, stderr=subprocess.PIPE,
            )
            for name, args in commands.items()
        }
    except (OSError, subprocess.CalledProcessError) as error:
        reason = (getattr(error, 'stderr', None) or str(error)).strip()
        print(f'Git metadata unavailable; continuing with file hashes: {reason}', flush=True)
        return {'status': 'unavailable', 'reason': reason}

    # Output errors remain fatal. Only Git invocation is optional.
    (HERE / 'working_tree.patch').write_text(outputs['patch'])
    (HERE / 'git_status_before.txt').write_text(outputs['status'])
    return {
        'status': 'available',
        'branch': outputs['branch'].strip(),
        'head': outputs['head'].strip(),
    }


def files_to_freeze():
    with (BASELINE / 'data/yeo2011_magnE_mean_series_ROI_master.csv').open() as f:
        rows = list(csv.DictReader(f))
    paths = {Path(row['full_file_path']) for row in rows}
    assert len(rows) == 7140 and len(paths) == 108
    items = [(p, 'source_field') for p in sorted(paths)]
    items += [(p, 'baseline') for folder in ['data', 'logs']
              for p in sorted((BASELINE / folder).rglob('*')) if p.is_file()]
    inputs = [
        REPO / 'atlases/Yeo2011/Yeo2011_7Networks_N1000.split_components.FSL_MNI152_1mm.nii.gz',
        REPO / 'atlases/Yeo2011/7Networks_ColorLUT_freeview.txt',
        REPO / 'resources/config/subject_scan_map.json',
        Path('/projects/p32903/Alex2/ect-results-tools/query_result_2.csv'),
        Path('/projects/p32903/Alex2/datasets/STU00225089/.clincal_notes/cgi_batch_latest_20261029_1207.xlsx'),
    ]
    items += [(p, 'analysis_input') for p in inputs]
    items += [(p, 'code') for folder in ['src', 'cli', 'runners', 'resources/config', 'docs']
              for p in sorted((REPO / folder).rglob('*'))
              if p.is_file() and p.suffix in ['.py', '.sh', '.slurm', '.json', '.md']]
    items += [(REPO / name, 'code') for name in ['pyproject.toml', 'README.md']]
    return items


def main():
    manifest = HERE / 'frozen_inputs.json'
    if manifest.exists():
        frozen = json.loads(manifest.read_text())
        execution_code = HERE / 'frozen_execution_code.json'
        entries = frozen['files']
        if execution_code.exists():
            entries = [e for e in entries if e['role'] != 'code']
            entries += json.loads(execution_code.read_text())['files']
        errors = []
        for entry in entries:
            p = Path(entry['path'])
            if not p.is_file() or digest(p) != entry['sha256']:
                errors.append(str(p))
        (HERE / 'post_run_hash_check.json').write_text(json.dumps({
            'checked_at_utc': datetime.now(timezone.utc).isoformat(),
            'files_checked': len(entries), 'changed': errors,
        }, indent=2) + '\n')
        print(f'Verified {len(entries)} hashes; {len(errors)} changed files.', flush=True)
        if errors:
            raise SystemExit(1)
        return

    git_metadata = capture_git_metadata()
    provenance = {
        'captured_at_utc': datetime.now(timezone.utc).isoformat(),
        'repository': str(REPO), 'branch': git_metadata.get('branch'),
        'head': git_metadata.get('head'), 'git_metadata': git_metadata,
        'baseline': str(BASELINE), 'candidate': str(HERE.parent),
        'python': platform.python_version(),
        'permutation_settings': {'n_permutations': 9999, 'seed': 42, 'batch_size': 256},
        'rules': {'roi': 'atlas label != 0 and field != 0',
                  'normalization': 'all nonzero GM/WM input field voxels, including outside Yeo atlas',
                  'network': 'equal weight per regional ROI mean',
                  'tolerance': {'rtol': 1e-12, 'atol': 1e-12}},
        'files': [],
    }
    for i, (p, role) in enumerate(files_to_freeze(), 1):
        stat = p.stat()
        provenance['files'].append({'path': str(p), 'resolved_path': str(p.resolve()),
            'role': role, 'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'sha256': digest(p)})
        if i % 25 == 0:
            print(f'Hashed {i} files', flush=True)
    manifest.write_text(json.dumps(provenance, indent=2) + '\n')
    print(f"Frozen {len(provenance['files'])} files to {manifest}", flush=True)


if __name__ == '__main__':
    main()
