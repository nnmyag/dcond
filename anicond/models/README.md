# The conductivity models (the study's code)

These files are the code that produced the manuscript's tensors, unchanged. The rest of the package only
prepares their inputs (labels, diffusion tensors, tracts on one grid) and writes their outputs.

| File | Model / role | Manuscript |
|---|---|---|
| `cond_models/base.py` | common interface: eigenvalues / eigenvectors of D (+ labels, tracts) -> `[X Y Z 6]` tensors | Section 2 |
| `cond_models/iso_seg.py` | **Iso**: σ_iso·I of each tissue | Section 2 |
| `cond_models/directmapping.py` | **DM**: direct mapping of D (SimNIBS 4.6's scaling and bounds) | Section 2 |
| `cond_models/volumenormalized.py` | **VN**: volume-normalized D (SimNIBS 4.6) | Section 2 |
| `cond_models/tractbased.py` | **TB** (proposed): structure tensor of the tracts in a window, coherence-scaled ratio, K-normalization, VN fallback | Section 2 |
| `core/cond/lib_tractref.py` | TB's window geometry, voxel -> tract index, structure tensor | Section 2 |
| `core/cond/lib_effcond.py` | effective conductivity (spherical mean) | Section 2 |
| `core/cond/lib_eigfix.py` | eigenvalue bounds (SimNIBS's and TB's fallback) | Section 2 |
| `core/cond/lib_tractbased_debug.py` | TB's optional diagnostics | – |
| `core/general.py` | the settings these files read: conductivity table, label ids, TB's thresholds (package version) | Table A1 |

Each model is called as `Model()(evals, evecs, segs=labels, streamlines=tracts_in_voxel_coordinates)` and
returns `[X Y Z 6]` tensors (S/m, xx xy xz yy yz zz along the voxel axes). `anicond.pipeline.estimate()` and
`anicond.api` call them for you.
