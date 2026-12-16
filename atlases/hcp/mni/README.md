# HCP-MMP1.0 labels for MNI visualization

This bundle supplies a fixed volumetric label grid for displaying already computed
parcel or cortex statistics. It contains the unmodified NIfTI, XML label table,
and license from [The HCP-MMP1.0 atlas in FSL](https://github.com/mbedini/The-HCP-MMP1.0-atlas-in-FSL),
pinned to commit `8706d2d38cbe31ed6165630b70e3ff0467d4bec3`.

The upstream project describes the associated structural template as ICBM 2009c
nonlinear asymmetric (`MNI152NLin2009cAsym`). Preserve the native 256 × 256 × 256,
1 mm geometry and affine; this differs from the bundled Yeo atlas's FSL MNI grid.
`source.json` records the original URLs, SHA-256 checksums, geometry, and label
conventions for an offline converter.

XML indices are the actual voxel values: left parcels use 1–180, right parcels
1001–1180, and 0 is background. Match the XML's `L_<region>` / `R_<region>` names
to the HCP lookup by name and hemisphere. The approved `7PL` → `7Pl` alias
matches the existing repository lookup. Cortex maps use the union of their
member parcel labels in each hemisphere.

The upstream distribution is licensed under GPL-3.0; its complete license is
included as `LICENSE.md`. Its preferred citation is:

Bedini M, Olivetti E, Avesani P, Baldauf D (2023). Accurate localization and
coactivation profiles of the frontal eye field and inferior frontal junction:
an ALE and MACM fMRI meta-analysis. *Brain Structure and Function* 228:997–1017.
[doi:10.1007/s00429-023-02641-y](https://doi.org/10.1007/s00429-023-02641-y).

For the original parcellation, also cite Glasser MF et al. (2016), A multi-modal
parcellation of human cerebral cortex. *Nature* 536:171–178.
[doi:10.1038/nature18933](https://doi.org/10.1038/nature18933).
