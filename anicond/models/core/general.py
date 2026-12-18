# -*- coding: utf-8 -*-
"""
Settings shared by the conductivity models (package version of the study's core/general.py).

The model files in cond_models/ and core/cond/ are the study's code, unchanged. They read their
settings from this module: the tissue conductivity table, the label ids and the TB tract-window
parameters of the manuscript.

Inputs : anicond/tables/conductivity_table.csv (or the file in ANICOND_COND_CSV)
Params : ANICOND_FREQ (environment) - conductivity column, 1hz (tDCS, default) or 10khz (TMS);
         use_conductivities(freq, csv) changes both at run time.
"""
import csv
import os

COND_COL_PREFIX = "conductivity_iso_"
DEFAULT_COND_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tables",
                                "conductivity_table.csv")
cond_csv_fpath = os.environ.get("ANICOND_COND_CSV", DEFAULT_COND_CSV)
cond_freq_in_use = os.environ.get("ANICOND_FREQ", "1hz")


def read_conductivity_table(fpath):
    """(names {id: tissue}, {freq: {id: S/m}}) of a conductivity table."""
    with open(fpath, newline="") as f:
        rows = list(csv.DictReader(f))
    names = {int(r["tissue_id"]): r["tissue"].strip() for r in rows}
    freqs = [c[len(COND_COL_PREFIX):] for c in rows[0] if c.startswith(COND_COL_PREFIX)]
    by_freq = {fr: {int(r["tissue_id"]): float(r[COND_COL_PREFIX + fr])
                    for r in rows if str(r[COND_COL_PREFIX + fr]).strip()}
               for fr in freqs}
    return names, by_freq


dict_tissue, dict_cond_by_freq = read_conductivity_table(cond_csv_fpath)
dict_cond_in_use = dict(dict_cond_by_freq[cond_freq_in_use])    # tissue id -> sigma_iso (S/m)

# --- label ids (head-model segmentation, Table A1) ---
ls_gm_seg = [8]                 # GM
ls_wm_seg = [13, 14]            # WM-related tissues: WM and brainstem (tensor statistics)
ls_aniso_seg = [13, 14, 4]      # tissues given an anisotropic tensor: WM-related + cerebellum
WM_ISO_COND = dict_cond_in_use[13]



def use_labels(wm=None, aniso=None):
    """Your own label ids: wm = WM-related tissues (statistics; the first one sets WM_ISO_COND), aniso = the
    tissues TB makes anisotropic (default: the study's 13, 14 and 13, 14, 4). Lists are updated in place."""
    global WM_ISO_COND
    if wm is not None:
        ls_wm_seg[:] = [int(x) for x in wm]
        WM_ISO_COND = dict_cond_in_use[ls_wm_seg[0]]
    if aniso is not None:
        ls_aniso_seg[:] = [int(x) for x in aniso]


# --- TB tract window (Section 2) ---
tract_window = 3                # window edge W (voxels of 2 mm); sphere radius 3 mm
tract_min_center_tracts = 10    # fewer tracts through the voxel -> VN fallback
tract_min_tangent_tracts = 3    # fewer in-window tangents -> VN fallback


def use_conductivities(freq=None, csv_fpath=None):
    """Switch the conductivity column (and optionally the table) for every model.
    The dict is updated in place, so the models that imported it see the change."""
    global cond_freq_in_use, cond_csv_fpath, dict_tissue, dict_cond_by_freq, WM_ISO_COND
    if csv_fpath:
        cond_csv_fpath = csv_fpath
        dict_tissue, dict_cond_by_freq = read_conductivity_table(csv_fpath)
    freq = freq or cond_freq_in_use
    if freq not in dict_cond_by_freq:
        raise ValueError(f"frequency {freq!r} not in the table: {sorted(dict_cond_by_freq)}")
    cond_freq_in_use = freq
    dict_cond_in_use.clear()
    dict_cond_in_use.update(dict_cond_by_freq[freq])
    WM_ISO_COND = dict_cond_in_use.get(ls_wm_seg[0], 0.0)
    return dict_cond_in_use
