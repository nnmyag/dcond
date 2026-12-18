# anicond: isotropic and anisotropic (DM, VN, tract-based) conductivity of the brain

Code and sample data for the manuscript *Tract-based Anisotropic Conductivity Modeling of the Human Brain: Implications for tDCS and TMS*.

## Where things are

```
anicond/models/        ★ THE CONDUCTIVITY MODELS: the study's code, unchanged (see anicond/models/README.md)
  cond_models/           iso_seg.py (Iso), directmapping.py (DM), volumenormalized.py (VN), tractbased.py (TB)
  core/cond/             TB's tract window and structure tensor, effective conductivity, eigenvalue bounds
anicond/tables/        conductivity tables: the study's (Table A1) and a SimNIBS-label preset
anicond/               the library around the models (inputs, grids, registration, outputs)
  api.py                 iso_conductivity_map, tensors_from_dwi, tensors_from_tracts, tensors_from_dti
  pipeline.py            the study's steps: DTI fit, tracking, running the models
  registration.py        rigid registration of the labels to the DWI (when they are not in the same space)
  tensors.py             resample_tensors, read_fsl_dtifit
  spaces.py              grids, label resampling, tract files, world-axis tensors
  compare.py             the manuscript's tensor measures (Table 2a)
  app/                   the "anicond" command, the sample-subject runner, a small web app
data/IXI258/           SAMPLE DATA: inputs/ (DWI, bval, bvec, labels) and reference/ (the study's tensors)
results/IXI258/        the expected demo results: tensor measures (CSV), graphs (PNG), sigma_iso map
examples/              DEMO SCRIPTS: example_1..3 (the three uses), example_4 (grids, FSL files), compare_models.py (model comparison)
tests/                 TESTS: test_anicond.py (synthetic phantom; with --sample, the sample subject)
                         install_requirements.py (check and install the packages the tests need, then run them)
quickstart.py          install what is missing, then run the demo
```

## What it does

| | Input | Output |
|---|---|---|
| **1. Iso map** | tissue labels (NIfTI) + conductivity table (CSV; built-in presets) | σ_iso map (NIfTI, S/m) |
| **2. Tensors from DWI** | processed DWI (NIfTI + bval + bvec) + tissue labels | DM, VN, TB (and Iso) conductivity tensors (NIfTI) |
| **3. Tensors from tracts** | whole-brain tracts (.trk, .tck, .trx, .vtk) + tissue labels (+ diffusion tensors) | TB (and DM, VN) conductivity tensors |

- **Iso:** isotropic, σ_iso per tissue. **DM:** direct mapping. **VN:** volume-normalized.
- **TB:** tract-based (proposed); the tensor follows the tracts around each voxel.

On the sample subject, the package reproduces the study's tensors. The field simulations (TMS, tDCS) are not part of the package: give the tensors to your own solver (Section 6).

## 1. Install

Python 3.9 or later. From this folder:

```bash
pip install .                   # the "anicond" package and command (".[plots]" adds the comparison graphs)
python quickstart.py            # or: install what is missing, then run the demo
```

## 2. Try it on the sample subject

```bash
anicond demo                                     # all models on IXI258 (about 2 min), checked against the study
python examples/example_1_iso_map.py             # 1. labels -> sigma_iso maps (1 Hz, 10 kHz)
python examples/example_2_tensors_from_dwi.py    # 2. DWI -> DTI, tracts, tensors (as "anicond demo")
python examples/example_3_tensors_from_tracts.py # 3. example 2's tracts (.trk, and as LPS .vtk) -> TB
python examples/compare_models.py                # model comparison as in the manuscript (table + graphs)
python examples/example_4_grids_and_files.py     # 4. resample tensors (1 mm), FSL dtifit tensors -> VN
python tests/test_anicond.py [--sample]          # tests (15 s; --sample: the sample subject too, 5 min)
```

**Tests on a new machine.** `python tests/install_requirements.py --run` checks the Python version and the packages in `requirements.txt` (installed, minimum version, importable), installs what is missing or too old with pip (into the Python that runs it; `--user` if it has no write permission), then runs the fast tests. Add `--sample` for the sample-subject tests, `--check` to only report, `--pytest` to also install pytest.

The outputs go to `anicond_output/IXI258/`. The expected results are in `results/IXI258/`:

```
model  s1/s3  angle seff/siso sperp/siso TB fallback
ISO     1.00      -     1.000      1.000           -
DM      2.47    0.0     0.993      0.762           -
VN      2.32    0.1     1.094      0.845           -
TB      4.11    7.2     1.016      0.566       39.6%
```

Means over the WM-related voxels (WM, brainstem) with a valid diffusion tensor: `s1/s3` anisotropy ratio σ₁/σ₃; `angle` between the main axes of the conductivity and diffusion tensors (degrees); `seff/siso` effective conductivity over the isotropic value; `sperp/siso` across-fiber conductivity over the isotropic value; `TB fallback` share of the voxels where TB had too few tracts and used VN. The manuscript reports them over 50 subjects (Table 2a, Figure 2).

## 3. Library

```python
import anicond

# 1. labels -> sigma_iso
anicond.iso_conductivity_map("labels.nii.gz", freq="1hz", out="sigma_iso.nii.gz")
anicond.iso_conductivity_map("final_tissues.nii.gz", cond_table="simnibs", out="sigma_iso.nii.gz")  # SimNIBS labels

# 2. DWI -> tensors (also saves the DTI tensor, FA and the tracts)
r = anicond.tensors_from_dwi("dwi.nii.gz", "dwi.bval", "dwi.bvec", "labels.nii.gz",
                             models=("iso", "dm", "vn", "tb"), freq="1hz", out_dir="out", subject="sub01")
tb = r["tensors"]["tb"]                         # nibabel image [X Y Z 6], S/m
r = anicond.tensors_from_dwi(..., voxel_mm=2.0)                       # reslice the DWI to 2 mm first
r = anicond.tensors_from_dwi(..., register="auto", structural="t1.nii.gz")  # labels not in the DWI's space

# 3. tracts -> tensors
r = anicond.tensors_from_tracts("tracts.tck", "labels.nii.gz", dti="out/sub01_dti_tensor.nii.gz",
                                models=("tb", "dm", "vn"), out_dir="out", subject="sub01")
r = anicond.tensors_from_tracts("tracts.vtk", "labels.nii.gz", space="lps", fallback="iso")  # TB without DTI
dti = anicond.read_fsl_dtifit("dtifit/dti")                           # FSL dtifit outputs as dti=
r = anicond.tensors_from_dti(dti, "labels.nii.gz", models=("dm", "vn"))  # DM / VN from tensors you have

# other grids and axes
fine = anicond.resample_tensors(tb, "head_model_grid.nii.gz", method="log-euclidean")
world = anicond.tensors_to_world(tb.get_fdata(), tb.affine)          # components along the world axes
```

Command line: `anicond iso | dwi | tracts | resample | gui` (`anicond <command> -h` for the options; `anicond gui` opens a small web app).

## 4. Inputs

### Tissue labels (all models)

- **Format:** a NIfTI of integer tissue ids, with a conductivity table that covers them.
- **Tables** (`cond_table=` / `--cond-table`):
  - `"study"` (default): `anicond/tables/conductivity_table.csv`, Table A1 of the manuscript (4 cerebellum, 5 CSF, 8 GM, 13 WM, 14 brainstem, ...);
  - `"simnibs"`: `anicond/tables/conductivity_table_simnibs.csv`, the ids of SimNIBS's `charm` (`final_tissues.nii.gz`: 1 WM, 2 GM, 3 CSF, 5 scalp, 6 eyes, 7 compact bone, 8 spongy bone, 9 blood, 10 muscle, 12 fat). Its `simnibs` column holds SimNIBS 4.6's default conductivities (`freq="simnibs"`); its `1hz` ... `10khz` columns hold Table A1's values for the same tissues (ids 4 and 11 have no Table A1 tissue). In charm's labels the cerebellum and brainstem are part of WM and GM, so TB makes WM (1) anisotropic;
  - your own CSV: a `tissue_id` column and one `conductivity_iso_<freq>` column per frequency (S/m). Optional 0/1 columns `wm_related` (statistics, registration), `anisotropic` (the tissues TB gives a tensor) and `intracranial` (tracking mask) set the label roles; without them, give `wm_labels=` and `aniso_labels=`.
- **Frequency** (`freq`): `1hz` (tDCS, the study's default) or `10khz` (TMS); the study table also has 10 Hz, 50 Hz, 2 kHz and 3 kHz.
- **Unknown ids** are an error (in `iso_conductivity_map`, `unknown="zero"` sets them to 0).
- **Grid:** any grid in the same world space as the DWI or tracts (or registered: Section 5); resampled with nearest neighbour onto the model grid.

### DWI (use 2)

| Requirement | Study (IXI) | Recommended |
|---|---|---|
| File | 4D NIfTI + FSL-style `.bval` / `.bvec` (as written by dcm2niix) | same |
| b-values | one b0 + 15 directions at b = 1000 s/mm² | single shell, b = 700–1000 s/mm², ≥ 30 directions, ≥ 1 b0 (b < 50) |
| Preprocessing | bias correction, intensity normalization, reorientation, resampling | + denoising, motion / eddy-current correction with the b-vectors rotated accordingly |
| Voxel size | 2 mm isotropic | **not exactly 2 mm**: near-isotropic (largest / smallest edge ≤ 1.25), about 1.5–2.5 mm |
| Brain mask | not needed (computed from the b0) | – |

**Voxel size.** TB's window is set in mm (`window_mm=6`: the study's 3 voxels of 2 mm, a sphere of 3 mm radius), so it keeps its size on other voxels. Its tract-count thresholds (10 tracts through a voxel, 3 in its window) were set on 2 mm voxels with one seed per voxel; between about 1.5 and 2.5 mm they behave similarly, outside that range a warning suggests `voxel_mm=2.0`. `voxel_mm=` reslices the DWI (trilinear) to isotropic voxels before the fit, for clearly anisotropic voxels (e.g. 1.8 × 1.8 × 3 mm) or very fine / coarse ones; the tensors are then on that grid.

### Tracts (use 3)

- **Content:** whole-brain streamlines (any tracking algorithm), in the **same world space as the labels**. The tract count sets TB's fallback share: voxels crossed by fewer than 10 tracts, or with fewer than 3 tracts inside the window, fall back. The study had about 57 000 tracts of ≥ 20 mm (one seed per 2 mm voxel), and 40% of WM voxels fell back to VN.
- **Formats:** `.trk`, `.tck`, `.trx` define their space (`.tck` and `.trx` are read with the labels, or `grid`, as reference). Legacy `.vtk` files have no space header, so set `space`: `"ras"` (world RAS mm: DIPY, MRtrix, this package), `"lps"` (world LPS mm: ITK-based tools, some 3D Slicer exports) or `"voxel"` (voxel indices of the grid).
- **Points:** tracts with points further apart than 1 mm are resampled to the study's step (0.875 mm); tracts shorter than 20 mm are dropped (`min_length_mm`).
- **Diffusion tensors (`dti=`)**, needed by DM and VN and by the study's TB (its VN fallback): the 6-component file saved by use 2 (`<subject>_dti_tensor.nii.gz`: xx xy xz yy yz zz along its voxel axes, mm²/s), `read_fsl_dtifit(prefix)` (FSL's `_tensor` or `_L1-3` / `_V1-3`; FSL's x flip for images with a positive determinant is undone), or `(dwi, bval, bvec)`. Without them only TB runs, with `fallback="iso"` (σ_iso in the fallback voxels), which differs from the study.

## 5. Grids, spaces and registration

- **One model grid.** All models work on one voxel grid: the DWI grid in use 2 (or its reslicing, `voxel_mm`); in use 3 the grid of `dti`, otherwise of the labels, unless `grid=` is given. The labels are resampled onto it with nearest neighbour.
- **When registration is needed.** Labels segmented from a T1 / T2 of the same session usually share the DWI's world space (both converted from one DICOM study), and need no registration. Labels from another session, from a tool that rewrote the header, or DWI moved during preprocessing, do.
- **`register=`** (`tensors_from_dwi`, `tensors_from_tracts`): `False` (default), `True`, or `"auto"` (register only when the labels miss the grid or the median FA in the WM labels is below 0.25). Rigid (DIPY, mutual information): with `structural=` (the T1 / T2 the labels come from), that image is registered to the mean b0; without it, an FA-like image of the labels is registered to the FA, as the study refined its own T2 → DWI registration. The transform is saved (`<subject>_dwi_to_labels.txt`) with the labels on the model grid; tracts are taken to be in the labels' space and move with them. Precision is about one DWI voxel: on the sample subject, labels given a header rotated by 6° and shifted by 6 mm move from 7.2 mm to 1.9 mm (mean over WM) from the study's alignment (test `test_registration_sample`), and even unmoved labels settle about 1 mm from it (the study aligned its 0.5 mm labels through the T2). Use registration to repair a wrong or missing alignment, not to refine a good one. Non-linear distortions (EPI) are not corrected: correct them in preprocessing.
- **Checks on the inputs:** labels that do not overlap the model grid are an error (partial overlap: a warning); a low median FA in the WM labels (IXI258: 0.35) warns of unregistered labels; for tracts, the share of points inside the brain labels and their agreement with the DTI main axis where FA > 0.4 (IXI258: 0.95; 0.60 when LPS tracts are read as RAS, whose mirror image still lies inside the brain).

## 6. Outputs and how to use them in a field solver

| File (`out_dir`) | Content |
|---|---|
| `<subject>_sigma_iso.nii.gz` | σ_iso map, S/m, on the labels' grid |
| `<subject>_<model>.nii.gz` | tensors `[X Y Z 6]`, S/m, components xx xy xz yy yz zz, model `iso_seg`, `aniso_dm`, `aniso_vn`, `aniso_tb` |
| `<subject>_dti_tensor.nii.gz`, `_dti_fa.nii.gz` | diffusion tensors (6 components, mm²/s) and FA |
| `<subject>_tracts.trk` | whole-brain tracts (use 2) |
| `<subject>_labels_dwi.nii.gz`, `_dwi_to_labels.txt` | labels on the model grid and the registration (if resampled / registered) |
| `<subject>_summary.csv` | the measures of Section 2 |

- **Component axes.** The components are along the **voxel axes** of the model grid, as DIPY's diffusion tensors are. For an oblique or flipped affine (the sample's is oblique), `tensors_to_world()` rotates them to the world axes (R C Rᵀ). Check which convention your solver expects.
- **Another grid.** `resample_tensors(tensors, target, method)` moves a tensor image to another grid (a head-model grid, or an isotropic voxel size in mm) and rotates the components to the target's voxel axes: `"log-euclidean"` (default; interpolates the matrix logarithms, keeps the tensors positive definite), `"linear"`, or `"nearest"` (no mixing of neighbouring tissues; the study's export to its 0.5 mm grid also took each tissue's tensor from the nearest DWI voxel of the same tissue).
- **The study's solver set-up:** the tensors were moved to the 0.5 mm head-model grid and given to SimNIBS 4.6 as conductivity tensors, with SimNIBS's own rescaling and eigenvalue caps disabled (Appendix A).
- **Where tensors apply.** DM and VN cover every voxel with a diffusion tensor; Iso and TB give σ_iso·I outside the anisotropic tissues. Use the σ_iso map or your solver's values for the other tissues.

## 7. Settings (the study's; Section 2, Appendix A.1)

- **DTI:** weighted least squares (DIPY) inside a dilated median-Otsu mask of the b0.
- **Tracking:** deterministic on CSA-ODF peaks (SH order 6, relative peak threshold 0.5, 45° separation). One seed per voxel, step 0.875 mm, inside FA ≥ 0.2 and the intracranial labels; tracts of 20 mm or longer are kept.
- **TB:** window 6 mm (`window_mm`; 3 voxels of 2 mm, a sphere of 3 mm radius; minimum in-window tract length max(1, h) voxels, with h = radius − 0.5); ratio r = 1 + 5c up to r_max = 6 (c: the tracts' coherence); the spherical mean of σ_eff is kept at σ_iso; fallback to VN (bounds σ₁ ≤ 3σ_iso, σ₁/σ₃ ≤ 9) when fewer than 10 tracts cross the voxel or fewer than 3 enter its window.
- **DM, VN:** SimNIBS 4.6's mappings and bounds.

Not included (described in Appendix A): the head model and its labels (FreeSurfer-based), DWI preprocessing, and the TMS and tDCS simulations.

## License and citation

- **Code** (`anicond/`, `examples/`, `tests/`, `quickstart.py`) and **results** (`results/`): [Creative Commons Attribution 4.0 (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). You may use, change and share them, also commercially, if you give credit: cite the paper and this deposit (`CITATION.cff`).
- **Sample data** (`data/`): from subject IXI258 of the IXI dataset (https://brain-development.org/ixi-dataset), distributed under CC BY-SA 3.0; the derived data here are shared under the same license.
- **How to cite:** the paper's reference will be added here when it is published. Until then, cite this deposit (see `CITATION.cff`).
