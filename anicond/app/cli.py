# -*- coding: utf-8 -*-
"""
Command line (or: python -m anicond <command>, from the package folder):

  anicond demo                                       all models on the sample subject (IXI258), checked against the study
  anicond iso    --labels L.nii.gz --out sigma.nii.gz [--freq 1hz] [--cond-table T.csv]
  anicond dwi    --labels L.nii.gz --dwi D.nii.gz --bval D.bval --bvec D.bvec [--models iso,dm,vn,tb] [--out DIR]
                 [--voxel-mm 2] [--window-mm 6] [--register no|yes|auto] [--structural T1.nii.gz]
  anicond tracts --tracts T.(trk|tck|trx|vtk) --labels L.nii.gz
                 [--dti DTI6.nii.gz | --fsl-dtifit PREFIX | --dwi .. --bval .. --bvec ..]
                 [--models tb,dm,vn] [--space ras|lps|voxel] [--fallback vn|iso] [--window-mm 6] [--register ..]
  anicond resample --tensors T6.nii.gz --target IMG.nii.gz|MM [--method log-euclidean|linear|nearest] --out F
  (--cond-table: a CSV, or the presets study (Table A1, default) / simnibs (SimNIBS charm labels))
  anicond gui    [--port 8765]                       the web app in the browser
"""
import argparse
import sys
import warnings

from .. import api
from . import runner
from .. import pipeline as pl


REG = {"no": False, "yes": True, "auto": "auto"}


def _models(text):
    ms = [m.strip().lower() for m in text.split(",") if m.strip()]
    bad = [m for m in ms if m not in pl.MODELS]
    if bad:
        raise argparse.ArgumentTypeError(f"unknown model(s) {bad}; choose from {','.join(pl.MODELS)}")
    return ms


def main(argv=None):
    ap = argparse.ArgumentParser(prog="anicond", description="Conductivity maps and tensors (Iso, DM, VN, TB).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--freq", default="1hz", help="conductivity column: 1hz (tDCS, default), 10khz (TMS), ...")
    common.add_argument("--cond-table", default=None, help="'study' (default), 'simnibs', or your own CSV "
                        "(columns as anicond/tables/conductivity_table.csv)")
    common.add_argument("--window-mm", type=float, default=api.WINDOW_MM, help="TB's window edge in mm (default 6)")
    common.add_argument("--register", choices=("no", "yes", "auto"), default="no",
                        help="rigid registration of the labels to the diffusion data")
    common.add_argument("--subject", default="subject", help="prefix of the output files")

    d = sub.add_parser("demo", help="run on the sample subject (IXI258)")
    d.add_argument("--models", type=_models, default=list(pl.MODELS))
    d.add_argument("--out", default=None)

    i = sub.add_parser("iso", parents=[common], help="labels -> sigma_iso map")
    i.add_argument("--labels", required=True)
    i.add_argument("--out", required=True, help="output NIfTI")
    i.add_argument("--unknown", choices=("error", "zero"), default="error", help="label ids missing from the table")

    w = sub.add_parser("dwi", aliases=["run"], parents=[common], help="DWI + labels -> tensors")
    w.add_argument("--labels", required=True, help="tissue labels (DWI grid, or another grid in the same world space)")
    w.add_argument("--dwi")
    w.add_argument("--bval")
    w.add_argument("--bvec")
    w.add_argument("--models", type=_models, default=list(pl.MODELS))
    w.add_argument("--out", default="anicond_output")
    w.add_argument("--no-tracts", action="store_true", help="do not save the tracts (.trk)")
    w.add_argument("--voxel-mm", type=float, default=None, help="reslice the DWI to isotropic voxels of this size")
    w.add_argument("--structural", default=None, help="with --register: the T1/T2 the labels come from")

    t = sub.add_parser("tracts", parents=[common], help="whole-brain tracts + labels (+ DTI) -> tensors")
    t.add_argument("--tracts", required=True)
    t.add_argument("--labels", required=True)
    t.add_argument("--dti", help="6-component diffusion tensor NIfTI (as saved by 'anicond dwi')")
    t.add_argument("--fsl-dtifit", help="FSL dtifit output prefix (reads <prefix>_tensor or _L1-3/_V1-3)")
    t.add_argument("--dwi")
    t.add_argument("--bval")
    t.add_argument("--bvec")
    t.add_argument("--models", type=_models, default=["tb"])
    t.add_argument("--space", default="ras", choices=("ras", "lps", "voxel"), help="coordinates of .vtk tracts")
    t.add_argument("--fallback", default="vn", choices=("vn", "iso"), help="TB voxels with too few tracts")
    t.add_argument("--out", default="anicond_output")

    r = sub.add_parser("resample", help="tensor image -> another grid")
    r.add_argument("--tensors", required=True)
    r.add_argument("--target", required=True, help="target image, or an isotropic voxel size in mm")
    r.add_argument("--method", default="log-euclidean", choices=("log-euclidean", "linear", "nearest"))
    r.add_argument("--out", required=True)

    g = sub.add_parser("gui", help="open the web app")
    g.add_argument("--port", type=int, default=8765)
    g.add_argument("--no-browser", action="store_true")

    a = ap.parse_args(argv)
    warnings.simplefilter("always")
    try:
        if a.cmd == "demo":
            print("\n" + runner.format_rows(runner.run_sample(models=a.models, out_dir=a.out)))
        elif a.cmd == "iso":
            api.iso_conductivity_map(a.labels, cond_table=a.cond_table, freq=a.freq, unknown=a.unknown, out=a.out)
        elif a.cmd in ("dwi", "run"):
            rows = runner.run(a.labels, a.dwi, a.bval, a.bvec, models=a.models, freq=a.freq, out_dir=a.out,
                              subject=a.subject, cond_csv=a.cond_table, save_tracts=not a.no_tracts,
                              voxel_mm=a.voxel_mm, window_mm=a.window_mm, register=REG[a.register],
                              structural=a.structural)
            print("\n" + runner.format_rows(rows))
        elif a.cmd == "tracts":
            dti = a.dti or ((a.dwi, a.bval, a.bvec) if a.dwi else None)
            if a.fsl_dtifit:
                from ..tensors import read_fsl_dtifit
                dti = read_fsl_dtifit(a.fsl_dtifit)
            api.tensors_from_tracts(a.tracts, a.labels, dti=dti, models=a.models, space=a.space, fallback=a.fallback,
                                    freq=a.freq, cond_table=a.cond_table, out_dir=a.out, subject=a.subject,
                                    window_mm=a.window_mm, register=REG[a.register])
        elif a.cmd == "resample":
            from ..tensors import resample_tensors
            try:
                target = float(a.target)
            except ValueError:
                target = a.target
            resample_tensors(a.tensors, target, method=a.method, out=a.out)
        else:
            from . import webapp
            webapp.serve(port=a.port, open_browser=not a.no_browser)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
