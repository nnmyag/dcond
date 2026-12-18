# -*- coding: utf-8 -*-
"""
A small web app (Python's standard library only): choose the inputs, models and frequency, run the
pipeline, follow the log, read the measures and look at slices of the tensors.

  anicond gui            (or: python -m anicond gui) -> http://127.0.0.1:8765

The server listens on this computer only (127.0.0.1); paths are paths on this computer.
Slice view: the colour is the direction of sigma_1 (red = left-right, green = anterior-posterior,
blue = superior-inferior), its strength the anisotropy; grey = the mean conductivity.
"""
import json
import os
import struct
import threading
import traceback
import webbrowser
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import nibabel as nib

from .. import pipeline as pl
from . import runner

WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
ZOOM = 4                                  # screen pixels per voxel
GREY_MAX = 0.4                            # S/m shown as the brightest grey

JOB = {"running": False, "log": [], "rows": None, "error": None, "out_dir": None, "subject": None}
LOCK = threading.Lock()


# ---------------------------------------------------------------- images
def png(rgb):
    """[H W 3] uint8 -> PNG bytes."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[i].tobytes() for i in range(h))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def tensor_slice_rgb(t6, z):
    """Direction-encoded colour of one axial slice of a [X Y Z 6] tensor field."""
    from cond_models.base import eig_from_tensor6
    s = t6[:, :, z, :]
    rgb = np.zeros(s.shape[:2] + (3,))
    on = np.abs(s).sum(-1) > 0
    if on.any():
        _, ev, evec = eig_from_tensor6(s[on])
        md = ev.mean(1)
        cfa = np.sqrt(1.5 * ((ev - md[:, None]) ** 2).sum(1) / np.maximum((ev ** 2).sum(1), 1e-20))
        a = np.clip(cfa / 0.5, 0, 1)[:, None]
        grey = np.clip(md / GREY_MAX, 0, 1)[:, None] * 0.6
        rgb[on] = grey * (1 - a) + np.abs(evec[:, :, 0]) * a
    return rgb


def scalar_slice_rgb(v, z, vmax):
    g = np.clip(v[:, :, z] / vmax, 0, 1)
    return np.repeat(g[..., None], 3, axis=-1)


def to_screen(rgb):
    """Voxel axes (x right, y anterior) -> screen (anterior up, subject's left on the left), zoomed."""
    img = np.flipud(np.transpose(rgb, (1, 0, 2)))
    img = np.repeat(np.repeat(img, ZOOM, 0), ZOOM, 1)
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


_cache = {}


def load_volume(fpath):
    st = os.stat(fpath).st_mtime
    if _cache.get(fpath, (None,))[0] != st:
        _cache[fpath] = (st, nib.load(fpath).get_fdata(dtype=np.float32))
    return _cache[fpath][1]


def layer_file(layer):
    d, s = JOB["out_dir"], JOB["subject"]
    if layer == "fa":
        return os.path.join(d, f"{s}_dti_fa.nii.gz")
    return os.path.join(d, f"{s}_{pl.MODELS[layer]}.nii.gz")


# ---------------------------------------------------------------- jobs
def start_job(p):
    with LOCK:
        if JOB["running"]:
            return False, "a run is in progress"
        JOB.update(running=True, log=[], rows=None, error=None)
    models = [m for m in p.get("models", []) if m in pl.MODELS] or list(pl.MODELS)
    freq = p.get("freq", "1hz")
    if p.get("source") == "sample":
        s = runner.sample_inputs()
        args = dict(labels=s["labels"], dwi=s["dwi"], bval=s["bval"], bvec=s["bvec"], subject=s["subject"],
                    reference_dir=s["reference_dir"])
    else:
        args = dict(labels=p.get("labels") or None, dwi=p.get("dwi") or None, bval=p.get("bval") or None,
                    bvec=p.get("bvec") or None, subject=p.get("subject") or "subject",
                    cond_csv=p.get("cond_table") or None)
    out_dir = p.get("out") or os.path.join("anicond_output", args["subject"])
    JOB.update(out_dir=os.path.abspath(out_dir), subject=args["subject"])

    def log(msg):
        with LOCK:
            JOB["log"].append(msg)

    def work():
        try:
            if not args.get("labels"):
                raise ValueError("the labels file is required")
            rows = runner.run(models=models, freq=freq, out_dir=out_dir, log=log, **args)
            with LOCK:
                JOB["rows"] = rows
        except Exception as exc:                       # shown in the page
            log(traceback.format_exc(limit=1))
            with LOCK:
                JOB["error"] = str(exc)
        finally:
            with LOCK:
                JOB["running"] = False
    threading.Thread(target=work, daemon=True).start()
    return True, ""


# ---------------------------------------------------------------- server
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):                         # quiet console
        pass

    def send(self, body, ctype="application/json", code=200):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path in ("/", "/index.html"):
            with open(os.path.join(WEB, "index.html"), "rb") as f:
                return self.send(f.read(), "text/html; charset=utf-8")
        if u.path == "/api/info":
            try:
                s = runner.sample_inputs()
            except FileNotFoundError:
                s = None
            return self.send({"models": pl.MODEL_NAMES, "freqs": list(pl.FREQS), "sample": s})
        if u.path == "/api/status":
            with LOCK:
                st = dict(JOB, log=list(JOB["log"]))
            layers = []
            if st["out_dir"] and not st["running"]:
                layers = [k for k in ("fa",) + tuple(pl.MODELS) if os.path.isfile(layer_file(k))]
            st["layers"] = layers
            return self.send(st)
        if u.path == "/api/slice.png":
            try:
                layer = q.get("layer", "tb")
                v = load_volume(layer_file(layer))
                nz = v.shape[2]
                z = int(np.clip(int(q.get("z", nz // 2)), 0, nz - 1))
                rgb = scalar_slice_rgb(v, z, 1.0) if layer == "fa" else tensor_slice_rgb(v, z)
                return self.send(png(to_screen(rgb)), "image/png")
            except Exception as exc:
                return self.send({"error": str(exc)}, code=404)
        if u.path == "/api/shape":
            try:
                return self.send({"nz": int(load_volume(layer_file(q.get("layer", "tb"))).shape[2])})
            except Exception as exc:
                return self.send({"error": str(exc)}, code=404)
        self.send({"error": "not found"}, code=404)

    def do_POST(self):
        if urlparse(self.path).path != "/api/run":
            return self.send({"error": "not found"}, code=404)
        n = int(self.headers.get("Content-Length", 0))
        ok, msg = start_job(json.loads(self.rfile.read(n) or b"{}"))
        self.send({"ok": ok, "error": msg}, code=200 if ok else 409)


def serve(port=8765, open_browser=True):
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}"
    print(f"anicond web app: {url}  (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
