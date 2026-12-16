#!/usr/bin/env python3
"""Inspect one native CAB-NP volume simulation and save numerical/overlay checks."""

from __future__ import annotations

import argparse
from collections import Counter
import importlib.metadata
import json
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _bootstrap import configure_imports
REPO = configure_imports()

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates

from _common import write_json
from _volume import _label_geometry, digest, extract_volume_values, load_atlas, run_extraction


def overlay(mesh, prepared, atlas, t1_path, path, title):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    t1 = nib.load(t1_path)
    image = np.asarray(t1.dataobj).squeeze()
    # Geometry already contains only WM=1/GM=2 tetrahedra; every parcel uses both.
    eligible = prepared["labels"] > 0
    indices, labels = prepared["indices"][eligible], prepared["labels"][eligible]
    points = mesh.nodes.node_coord[mesh.elm.node_number_list[indices, :4] - 1].mean(axis=1)
    voxel = nib.affines.apply_affine(np.linalg.inv(t1.affine), points)
    colors = (labels.astype(float) * .618033988749895) % 1
    upper = np.percentile(image[image > 0], 99.5)
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    for row, axis in enumerate((2, 1)):
        for column, quantile in enumerate((.2, .5, .8)):
            cut = int(np.rint(np.quantile(voxel[:, axis], quantile)))
            panel = axes[row, column]
            image_plane = image[:, :, cut] if axis == 2 else image[:, cut, :]
            xy = (0, 1) if axis == 2 else (0, 2)
            selected = np.abs(voxel[:, axis] - cut) <= .5
            panel.imshow(image_plane.T, origin="lower", cmap="gray", vmin=0, vmax=upper)
            panel.scatter(voxel[selected, xy[0]], voxel[selected, xy[1]], c=colors[selected],
                          cmap="hsv", vmin=0, vmax=1, s=.7, alpha=.75, linewidths=0, rasterized=True)
            panel.set_title(f"Native T1 voxel {'z' if axis == 2 else 'y'}={cut}")
            panel.set_xlim(0, image_plane.shape[0] - 1)
            panel.set_ylim(0, image_plane.shape[1] - 1)
            panel.set_aspect("equal")
            panel.set_axis_off()
    fig.suptitle(title + "\nCAB-NP labels at native included-tissue tetrahedron barycenters; colors identify parcels", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return {"path": str(Path(t1_path).resolve()), "shape": list(image.shape), "affine": t1.affine.tolist(),
            "n_overlay_barycenters": len(indices)}


def independent_checks(mesh, field, prepared, atlas, raw, deformation_path):
    image = nib.load(deformation_path)
    deformation = np.asarray(image.dataobj).squeeze()
    checks = []
    for structure in ("Brainstem", "Cerebellum", "Thalamus", "Pallidum"):
        candidates = atlas.labels.loc[atlas.labels.roi_name.str.contains(structure)]
        for row in candidates.itertuples(index=False):
            mask = prepared["labels"] == row.KEYVALUE
            indices = prepared["indices"][mask]
            indices = indices[np.isfinite(field[indices])]
            if not len(indices):
                continue
            vertices = mesh.nodes.node_coord[mesh.elm.node_number_list[indices, :4] - 1]
            # Independent determinant volumes and explicit weighted sum; production uses cross/dot and np.average.
            weights = np.abs(np.linalg.det(vertices[:, 1:] - vertices[:, :1])) / 6
            expected = float(np.sum(weights * field[indices]) / np.sum(weights))
            centers = vertices.mean(axis=1)[:3]
            voxel = nib.affines.apply_affine(np.linalg.inv(image.affine), centers)
            mapped = np.column_stack([map_coordinates(deformation[..., i], voxel.T, order=1,
                                                      mode="constant", cval=np.nan) for i in range(3)])
            atlas_voxel = np.rint(nib.affines.apply_affine(np.linalg.inv(atlas.affine), mapped)).astype(int)
            sampled_labels = atlas.volume[tuple(atlas_voxel.T)]
            checks.append({"roi_org": row.roi_org, "roi_name": row.roi_name, "KEYVALUE": int(row.KEYVALUE),
                           "n_valid": len(indices), "independent_weight_mm3": float(weights.sum()),
                           "extracted_mean": raw[row.roi_org], "independent_mean": expected,
                           "unweighted_mean": float(field[indices].mean()),
                           "absolute_difference": abs(raw[row.roi_org] - expected),
                           "independent_transform_samples": len(centers),
                           "independent_transform_label_matches": int((sampled_labels == row.KEYVALUE).sum())})
            break
    if len(checks) != 4:
        raise ValueError("Pilot requires supported brainstem, cerebellar, thalamic, and pallidal parcels for four independent checks")
    return checks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--query-path", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--field-name", default="magnE_mean")
    args = parser.parse_args(argv)
    started = time.monotonic()
    # Import before reserving output: the installed build may require MPI runtime support.
    from simnibs import read_msh
    from simnibs.utils.file_finder import SubjectFiles

    query = pd.read_csv(args.query_path, dtype=str, keep_default_na=False)
    selected = query.loc[query.dataset_root.eq(args.dataset) & query.full_file_path.map(
        lambda value: Path(value).name == "tdcs_uq_gpc.msh")]
    if selected.empty:
        raise ValueError(f"No native result meshes are inventoried for dataset {args.dataset!r}")
    preferred = selected.loc[selected.model_type_dir.eq("skin_double") & selected.step.eq("step_0")]
    row = (preferred if len(preferred) else selected).iloc[0].to_dict()
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    atlas_dir = REPO / "atlases/ColeAnticevicNetPartition-master"
    stem = "CortexSubcortex_ColeAnticevic_NetPartition_wSubcorGSR_parcels_LR"
    atlas = load_atlas(atlas_dir / (stem + ".dlabel.nii"), atlas_dir / (stem + "_LabelKey.txt"), args.field_name)
    captured = {}
    def loader(path):
        begin = time.monotonic()
        print(f"Loading native pilot mesh: {args.dataset}", flush=True)
        mesh = read_msh(path)
        captured["mesh"] = mesh
        captured["field"] = np.asarray(next(item.value for item in mesh.elmdata if item.field_name == args.field_name)).reshape(-1)
        captured["mesh_load_seconds"] = time.monotonic() - begin
        return mesh
    subject = SubjectFiles(subpath=row["m2m_dir"])
    fingerprints = {}
    raw, diagnostics, metadata = extract_volume_values(
        row["full_file_path"], row["m2m_dir"], atlas, field_name=args.field_name,
        cache_dir=output / "prepared_labels", mesh_loader=loader, fingerprints=fingerprints)
    prepared, _, reused = _label_geometry(captured["mesh"], atlas, subject.conf2mni_nonl,
        cache_dir=output / "prepared_labels", chunk_size=100000, fingerprints=fingerprints)
    checks = independent_checks(captured["mesh"], captured["field"], prepared, atlas, raw, subject.conf2mni_nonl)
    passed = all(item["absolute_difference"] <= 1e-12 and
                 item["independent_transform_label_matches"] == item["independent_transform_samples"] for item in checks)
    t1 = overlay(captured["mesh"], prepared, atlas, subject.reference_volume,
                 output / "native_T1_parcel_overlay.png", args.dataset)
    pd.DataFrame(diagnostics).merge(atlas.labels[["roi_org", "roi_name"]], on="roi_org", validate="one_to_one").to_csv(
        output / "roi_summary_diagnostics.csv", index=False)
    pd.DataFrame([{"roi_org": key, "mean": value} for key, value in raw.items()]).to_csv(output / "roi_means.csv", index=False)
    pd.DataFrame(checks).to_csv(output / "independent_mean_checks.csv", index=False)
    # Publish the real CLI extraction contract as well, reusing the already read
    # mesh and its immutable scalar field instead of reading a second 2.8 GB file.
    from _inputs import simulation_inventory
    pinned_path = output / "simulation_summary.csv"
    simulation_inventory(pd.DataFrame([row])).to_csv(pinned_path, index=False)
    def reuse_mesh(path):
        if Path(path).resolve() != Path(row["full_file_path"]).resolve():
            raise ValueError("Pilot extraction attempted to load a different simulation.")
        mesh = captured["mesh"]
        mesh.elmdata = [SimpleNamespace(field_name=args.field_name, value=captured["field"])]
        mesh.nodedata = []
        return mesh
    extraction = run_extraction(
        pinned_path, args.query_path, output / "extraction",
        atlas_path=atlas_dir / (stem + ".dlabel.nii"), key_path=atlas_dir / (stem + "_LabelKey.txt"),
        field_name=args.field_name, cache_dir=output / "prepared_labels", mesh_loader=reuse_mesh)
    empty = [item for item in diagnostics if item["status"] != "ok"]
    stat = Path(row["full_file_path"]).stat()
    manifest = {
        "status": "numerical_checks_passed" if passed else "numerical_check_failed",
        "anatomical_qc_status": "native_overlay_ready_for_review", "simulation": row,
        "field_name": args.field_name, "field_location": "scalar ElementData", "field_scaling": "none",
        "tissue_policy": "WM tag 1 and GM tag 2 for every CAB-NP volume parcel; exclude other model tissues",
        "mesh_size_bytes": stat.st_size, "mesh_mtime_ns": stat.st_mtime_ns,
        "mesh_load_seconds": captured["mesh_load_seconds"], "extraction": metadata,
        "atlas_provenance": atlas.provenance, "native_T1": t1,
        "official_extraction_dir": str(extraction),
        "official_extraction_manifest_sha256": digest(extraction / "manifest.json"),
        "cache_reuse_verified": reused, "n_parcels": len(diagnostics), "n_empty_parcels": len(empty),
        "parcel_status_counts": dict(Counter(item["status"] for item in diagnostics)),
        "empty_parcels": empty, "independent_checks": checks,
        "elapsed_seconds": time.monotonic() - started,
        "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2,
        "simnibs_version": importlib.metadata.version("simnibs"),
        "charm_provenance": {name: {"path": str(path.resolve()), "sha256": digest(path)}
                             for name in ("settings.ini", "charm_log.html")
                             if (path := Path(row["m2m_dir"]) / name).is_file()},
        "template_provenance_limit": "Headers and bundled templates support the FSL MNI152 frame; numerical tests and overlays do not independently establish anatomical registration accuracy.",
    }
    write_json(output / "validation.json", manifest)
    print(json.dumps({"output_dir": str(output), "status": manifest["status"], "n_empty_parcels": len(empty),
                      "peak_rss_gib": manifest["peak_rss_gib"], "elapsed_seconds": manifest["elapsed_seconds"]}), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
