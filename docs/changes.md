# Changes

## Unreleased

- The documentation no longer suggests values for the ConSH white-matter
  penalty (`--wm-ridge`, `--wm-ridge-anchor`). It stays off by default, and
  the ConSH page of the user guide now reports what it costs: at a fraction of
  0.03 the largest peak is 17–24% lower where the white-matter signal is weak
  and 7–14% fewer voxels hold two or more fibers, for a small gain in
  repeatability. Without the penalty, ConSH peak amplitudes on multi-shell
  data match MRtrix3 multi-shell multi-tissue CSD within 0.003.

## 0.3.1

- Peaks written to ODX no longer hold the same fibre twice. The peak finder
  (odx-rs 0.3.3) applied its 25° separation rule before refining each peak on
  the SH series, so two seeds on one lobe near the edge of its search
  hemisphere could refine onto the same axis, usually with opposite signs.
  In 0.3.0 ConSH archives this added 7–18% duplicate fixels. SH coefficients
  and scalar maps are unchanged; re-export to correct existing peaks.

## 0.3.0

- Continuous-b multi-tissue CSD (ConSH) for non-shelled and multi-shell data:
  dense-b response estimation with three row estimators (Gaussian-in-b kernel,
  constrained smooth fit, and the parametric response of Morez et al., 2021),
  joint deconvolution with an optional noise-floor compartment, per-voxel
  gradient-nonlinearity correction, output in absolute signal units (or on
  the per-voxel S/S0 scale with `--per-voxel-s0`), and pooling of responses
  across scans. Command-line tools `consh` and `consh-response`;
  Python `consh_pipeline`, `ConshModel`, `ConshFit`, `DenseBResponses` and
  `estimate_dense_b_responses`.
- A page with the commands for a group ConSH analysis.
- Loading a DWI streams its volumes into a voxel-contiguous float32 array, and
  numpy inputs are borrowed rather than copied, lowering peak memory.
- `DWI.source` records the file a series was read from; exported derivatives
  name it as their source.

## 0.2.0

- 3D-SHORE fitting stops with an error on data with a single non-zero b-value
  shell, whose radial decay it cannot determine. `allow_single_shell` /
  `--allow-single-shell` fits such data for orientation information only;
  propagator-derived scalars are then not computed. Underdetermined fits
  without L1 regularization are flagged.
- New QC columns: `fixel_chain_length`, the FA-weighted mean length of
  fiber chains formed by the principal directions, and `gradient_table_ratio`,
  which checks the 24 axis permutations and flips of the gradient table. A
  permuted or flipped table is reported by name.
- The QC data dictionary uses only BIDS-defined keys; the corresponding
  DSI Studio column is named in each description instead of a `Replaces` key.

## 0.1.0

First release.

- Image-quality metrics: neighboring DWI correlation, DWI contrast ratio,
  outlier slices and fixel coherence (`cs-qc`, `cs_dmri.qc`).
- 3D-SHORE fitting with L1, L2 and non-negative-ODF estimators; ODFs, peaks,
  propagator-derived scalars and signal synthesis.
- RESTORE diffusion tensor fitting.
- Three-tissue response estimation, SS3T-CSD and multi-tissue intensity
  normalization.
- Python interface.
- Export of orientation results to ODX, DSI Studio, dipy PAM5 and MRtrix3
  formats.
