# Continuous-b multi-tissue CSD (ConSH)

Multi-shell multi-tissue constrained spherical deconvolution (MSMT-CSD;
Jeurissen et al., 2014) estimates a white-matter fiber orientation distribution
(fODF) together with isotropic gray-matter and CSF compartments, using one
response function per tissue and per b-value shell. Acquisitions that do not
sample q-space on shells, such as Cartesian (DSI-like) and compressed-sensing
DSI schemes, have many distinct b-values with few directions each, and rounding
them into shells discards information.

ConSH (continuous-b spherical harmonic deconvolution) removes the need for
shells. The tissue responses are defined on a dense grid of b-values
(`0, step, 2·step, …`), each measurement is modeled with the response at its
own b-value, and all tissues are fit jointly in every voxel. On a shelled
acquisition it reduces exactly to MSMT-CSD. Deconvolution of non-shelled data
against responses defined continuously in b was also described independently
by Morez et al. (2021), whose parametric response model is available as one of
the response estimators below.

```python
fit = cs.consh_pipeline(dwi)                 # responses, deconvolution, normalization
fit.export("consh.odx")                      # or .fz, .pam5, .mif, a fixel directory, ...

responses = cs.estimate_dense_b_responses(dwi)
fit = cs.ConshModel(dwi.gtab, responses).fit(dwi).mtnormalise()
```

```bash
consh --dwi dwi.nii.gz --bval dwi.bval --bvec dwi.bvec --mask mask.nii.gz \
      --odx consh.odx --write-responses-to responses/
```

## Acquisition requirements

Separating three tissues requires diffusion data at three or more distinct
b-values, b=0 included, as MRtrix3's `msmt_csd` requires at least as many shells
as tissues. b-values within 50 s/mm² of each other count as one. Data with b=0
and a single b-value cannot separate three tissues, and ConSH stops with an
error; such data are analyzed with {doc}`single-shell three-tissue CSD
<multitissue>`.

## Dense-b response functions

Single-fiber white-matter, gray-matter and CSF voxels are selected as for SS3T
(Dhollander et al., 2016; see {doc}`multitissue`), from a RESTORE tensor fit.
Their signals are divided by one per-scan reference, the median b=0 signal of
the single-fiber white-matter voxels, which removes receiver gain while keeping
the relative amplitudes of the tissues (the CSF b=0 signal is about 2.6 times
that of white matter), as MRtrix3's `amp2response` does. The rows of the
dense-b responses are then estimated from the pooled samples with one of three
estimators:

`kernel`
: Each row is fit on its own from the samples within a Gaussian window in b
  (width `sigma_b`, default 150 s/mm²). On shelled data the rows match
  per-shell responses; on sparse non-shelled schemes the rows between sampled
  b-values have little support.

`smooth`
: All rows are fit jointly, with the response interpolated linearly in b
  between rows, a smoothness penalty across rows, and constraints that hold at
  any SH order: the spherical mean is non-negative and does not increase with b,
  and the white-matter zonal coefficients alternate in sign. Suited to sparse
  non-shelled sampling and to gradient-deviated b-values.

`dki`
: The parametric response of Morez et al. (2021): an axially symmetric
  diffusion-kurtosis signal plus a constant offset (seven parameters for white
  matter, four for gray matter and CSF), fit to all samples at once and
  constrained not to increase with b. It needs three or more distinct non-zero
  b-values.

`auto` (the default) chooses between `kernel` and `smooth`: with a
gradient-deviation field, `smooth` when the field shifts b-values by more than
`sigma_b` (95th percentile over the mask); without one, `smooth` when the fit
interpolates in b and `kernel` otherwise.

## Deconvolution

Each voxel's signal, divided by its own mean b=0 signal, is fit by
inequality-constrained least squares with the white-matter fODF amplitude
constrained non-negative on a dense set of directions and the gray-matter and
CSF amplitudes constrained non-negative. Each measurement is modeled with the
response row nearest its b-value, or with linear interpolation between the two
bracketing rows (`b_interp`, `--b-interp`).

A fourth, constant compartment absorbs the magnitude noise floor (on by
default; `noise_floor=False`, `--no-noise-floor`). The noise floor is additive
in absolute signal units while the tissue model is multiplicative, so in voxels
with a much lower b=0 signal than the response voxels (cisternal and
subarachnoid CSF, non-brain tissue inside the mask) the tissue responses cannot
reproduce it, and without this compartment the excess is assigned to the
white-matter fODF.

### The white-matter penalty

An L2 penalty on the white-matter coefficients with l ≥ 2 is available: with
one weight for all voxels (`wm_ridge`, `--wm-ridge`), or with the weight chosen
per voxel as the largest that keeps the residual within a given fraction of the
unpenalized fit (`wm_ridge_anchor`, `--wm-ridge-anchor`). `wm_ridge_relative`
scales the weight so that one setting means the same across acquisitions. The
penalty is off by default, and we recommend leaving it off.

The per-voxel penalty was evaluated with relative scaling at fractions from
0.01 to 0.25, on repeated sessions of three participants who each had a
multi-shell scan and sparse non-shelled scans, and of a fourth with a dense
Cartesian scan and sparse subsets of it. All scores are in cerebral white
matter and between different sessions. The means over the three participants:

| Scan | Fraction | Repeatability | Agreement | Crossings recovered | Voxels with ≥ 2 fibers | Peak amplitude, weak voxels |
|---|---|---|---|---|---|---|
| Multi-shell | 0 | 0.933 | 0.933 | 83% | 35% | 1.00 |
| | 0.01 | 0.938 | 0.935 | 80% | 33% | 1.00 |
| | 0.03 | 0.947 | 0.935 | 74% | 30% | 0.82 |
| | 0.05 | 0.952 | 0.934 | 69% | 28% | 0.76 |
| | 0.10 | 0.960 | 0.929 | 61% | 24% | 0.67 |
| Sparse non-shelled | 0 | 0.882 | 0.861 | 75% | 35% | 1.00 |
| | 0.01 | 0.887 | 0.864 | 74% | 34% | 0.98 |
| | 0.03 | 0.895 | 0.868 | 71% | 32% | 0.83 |
| | 0.05 | 0.901 | 0.870 | 68% | 31% | 0.77 |
| | 0.10 | 0.910 | 0.870 | 63% | 28% | 0.69 |

Repeatability is the angular correlation between the fODFs of the same scan in
two sessions, at the same setting. Agreement is the angular correlation with
the unpenalized multi-shell scan of another session. Crossings recovered is the
share of that scan's voxels with two or more fibers in which the fit also has
two or more. The last column is the largest peak relative to no penalty, in
voxels where it is 0.10 to 0.30 without the penalty.

Repeatability rises with every increase of the penalty, up to the largest
fraction tested, as it does for any smoothing, so it cannot select a setting.
Agreement with the unpenalized multi-shell scan gains 0.002 to 0.009 at its
best, and the direction of the largest peak changes by less than 0.1°. Against
that, at 0.03 the fit recovers 4 to 9 percentage points fewer crossings, 7 to
14% fewer voxels hold two or more fibers, and the largest peak is 17 to 24%
lower where the white-matter signal is weak. Peaks above 0.40 were unchanged
in the three participants with multi-shell scans.

The loss of amplitude is what separates ConSH from multi-shell multi-tissue CSD
on the same data. Against MRtrix3 `dwi2fod msmt_csd` fits of the multi-shell
scan (10 sessions), the largest peak of the unpenalized ConSH fit differed by
less than 0.003 in every amplitude band (median over voxels). At 0.03 it was
0.055 lower where the MRtrix3 peak is 0.10 to 0.30, and within 0.005 above
0.40. Anything that
thresholds the fODF amplitude, such as tractography seeding and stopping or
fixel detection, therefore treats a penalized fit differently at the edge of
white matter.

## Gradient nonlinearity

A gradient-deviation field (a 9-component image on the DWI grid, such as
qsiprep's `*_graddev.nii.gz`, which stores `T`, or an HCP/FSL `grad_dev.nii.gz`,
which stores `T − I`) gives every voxel its own effective gradient directions
and b-values. With a field, the tensor fit, the response estimation and the
deconvolution all use the per-voxel tables, the response is interpolated in b,
and the dense-b grid is extended to the largest effective b-value. This corrects
the direction-dependent b-value error that rotating a fitted fODF afterwards
cannot. Responses read from disk must cover the extended grid.

## Normalization and outputs

The final step is the multi-tissue intensity normalization of MRtrix3's
`mtnormalise` (see {doc}`multitissue`). The noise-floor compartment is not
part of the tissue sum but is divided by the same bias field, so it stays on
the scale of the gray-matter and CSF amplitudes.

The `consh` tool writes the white-matter fODF (SH coefficients in the MRtrix3
basis) and the gray-matter and CSF maps as NIfTI images, with the noise floor
as a `_noisefloor.nii.gz` image next to the white-matter output, or one ODX
file. The ODX header records the dense-b responses, the grid step and a
BIDS-style description of how the fit was made, including whether the output is
in absolute signal units and the reference b=0 signal (`ReferenceB0Signal`): the
median b=0 in a white-matter mask, the single-fiber voxels, or voxels where the
fitted white-matter fraction exceeds 0.7, in that order of preference. From
Python, fits can also be exported to DSI Studio, dipy and MRtrix3 formats (see
{doc}`export`).

## Signal units

Fiber density (the apparent fiber density of Raffelt et al., 2012) is
comparable across subjects only when the fODF amplitude is proportional to the
signal and the same response functions are used for every subject (Dhollander,
Clemente et al., 2021; Smith et al., 2022). ConSH therefore writes fODFs in
absolute signal units: each voxel is fitted on the S/S0 scale (its signal
divided by its own b=0 signal), and the fitted coefficients are multiplied back
by the voxel's b=0 signal. This is equivalent to deconvolving the absolute
signal, while keeping the ratio of penalty to data constant across voxels. It
relies on the final normalization, which removes the smooth bias field and the
remaining global scale.

With `quantitative=False` (`--per-voxel-s0`) the fODFs stay on the per-voxel
S/S0 scale, on which the tissue compartments of a voxel sum to about one. The
orientations are the same on both scales, but on the S/S0 scale fiber density
is a fraction of the voxel's signal: it falls where CSF, which is bright at
b=0, shares the voxel, and in voxels with a small b=0 signal, at the edge of
the brain or after denoising that removes the noise floor, the division can
give very large spurious fODFs. The normalization can be skipped
(`--no-normalize`) only on this scale.

For a study, a group-average response is estimated in three passes: a response
for every scan (`--write-responses-to`), one pooled response (`consh-response
mean`), and every scan refit with it (`--read-responses-from`).
{doc}`consh_group` gives the commands.

Pooling follows MRtrix3's `responsemean`: each scan's response is first rescaled
by the geometric mean over rows of the ratio of the group's mean l=0 term to its
own, which compensates differences in b=0 contrast between scans, and the
rescaled responses are then averaged (or their median taken). The deviation of
each scan from the pool is reported; a scan far from the others usually has a
poor single-fiber selection. All scans must share the grid step, the maximum
b-value and the white-matter SH order. Because ConSH uses every b-value, fiber
densities from acquisitions with different maximum b-values are not on the same
scale even with the same response, so a study should use one protocol.

Further points for comparisons across subjects:

- Keep the normalization target fixed (the default 1/√(4π)) rather than the
  median, so that the scale is the same for every subject.
- The noise-floor compartment removes signal from the white-matter fODF by
  design. Where conventional three-tissue fractions are needed, renormalize the
  three tissues to sum to the target or fit without the compartment.
- MRtrix3's fixel-based analysis and SIFT2 tools read the NIfTI outputs, or the
  white-matter fODF exported as an MRtrix3 SH image.
- Peak thresholds given as a fraction of the median dominant-peak amplitude
  (`--peak-min-amplitude-frac`) mean the same on both scales and across
  acquisitions, unlike absolute thresholds.
