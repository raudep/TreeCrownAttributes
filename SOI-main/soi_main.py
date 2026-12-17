"""
soi_main.py - headless "main" for the SOI-main repository
==========================================================

Zhao, Y. et al. (2026) Spatial occupancy index of tree crown. Remote Sensing of
Environment 335, 115277.

The repository ships every step as a Tk/Qt GUI that processes a *folder* of
crowns. This file runs the repository's own functions on ONE crown point cloud
without opening any window. None of the original .py files are modified; they
are imported (or, for the one file that does not compile, partially loaded)
from `repo_dir`.

What comes from the repo (called as-is)
    S_SR      PSR_TO_Volume.PoissonReconstructionTool.process_files
    H         CE_TO_CSC_plot(tree).CanopyEntropyCalculator.calculate_canopy_entropy
    n_crit    CESC_TO_SOI.AlphaShapeApp.generate_alpha_shape
              + extract_non_manifold_vertices
    V_voxel   Optimize_Voxel_Size.voxel_volume
    SOI       Calculating_the_SOI.calculate_soi_indicators
    (extra)   Normalized_Density.PointCloudDensityApp.calculate_density_metrics

What is NOT in the repo and is implemented here from the paper (marked GLUE)
    - 3D-ASV Steps 2-3: iterative alpha search, alpha from alpha_max down by
      0.05, alpha_opt = argmin |S_alpha - S_SR|                (Eqs. 1-2)
    - V_alpha = sum of alpha-complex tetrahedra; points outside the alpha solid
      are voxelised -> V_optimal = V_alpha + V_voxel           (Eqs. 3-5)
    - rho_O = N_crown / (n_unit * V_optimal)                   (Eq. 6)
    - mu_O  = sum(I_i - I_plot) / (n * I_plot * V_optimal)     (Eq. 7)
    - phi_O = n_critical / N_crown                             (Eq. 9)

Alpha convention: the paper's alpha is a circumsphere RADIUS in metres (alpha=10
~ convex hull). The `alphashape` package used by CESC_TO_SOI.py expects
1/radius, so CESC is run with alphashape(points, 1/alpha_opt).
"""

import ast
import importlib.util
import os
import shutil
import sys
import tempfile
import types

os.environ.setdefault("MPLBACKEND", "Agg")  # never open matplotlib windows

import numpy as np

__all__ = ["SOIRepo", "load_repo", "compute_soi_components", "combine_soi"]


# ---------------------------------------------------------------------------
# Stand-ins for the Tk widgets the repo classes write to
# ---------------------------------------------------------------------------
class _Var:
    """Replaces tk.StringVar / DoubleVar / IntVar / BooleanVar."""

    def __init__(self, master=None, value=None, *a, **k):
        self._v = value

    def get(self):
        return self._v

    def set(self, v):
        self._v = v


class _Widget:
    """Replaces progress bars, labels and the root window."""

    def __init__(self, *a, **k):
        self._d = {}

    def __setitem__(self, k, v):
        self._d[k] = v

    def __getitem__(self, k):
        return self._d.get(k)

    def __getattr__(self, name):  # start/stop/config/after/update/... -> no-op
        return lambda *a, **k: None


def _make_stub(logger, **vars_):
    s = types.SimpleNamespace()
    s.root = _Widget()
    s.progress = _Widget()
    s.status_label = _Widget()
    s.status_text = _Var(value="")
    s.log_message = logger
    for k, v in vars_.items():
        setattr(s, k, _Var(value=v))
    return s


def _install_tk_stub_if_missing():
    """Some Python builds have no tkinter. The repo only needs it at import
    time, so a dummy module is enough for headless use."""
    try:
        import tkinter  # noqa: F401
        import tkinter.ttk  # noqa: F401
        return False
    except Exception:
        pass
    tk = types.ModuleType("tkinter")
    for n in ("StringVar", "DoubleVar", "IntVar", "BooleanVar"):
        setattr(tk, n, _Var)
    for n in ("Tk", "Toplevel", "Text", "Frame", "Label"):
        setattr(tk, n, _Widget)
    for n in ("W", "E", "N", "S", "END", "LEFT", "RIGHT", "BOTH", "VERTICAL"):
        setattr(tk, n, n.lower())
    sub = {}
    for name in ("filedialog", "messagebox", "ttk"):
        m = types.ModuleType("tkinter." + name)
        m.__getattr__ = lambda attr: _Widget
        setattr(tk, name, m)
        sub["tkinter." + name] = m
    sys.modules["tkinter"] = tk
    sys.modules.update(sub)
    agg = types.ModuleType("matplotlib.backends.backend_tkagg")
    agg.FigureCanvasTkAgg = _Widget
    sys.modules["matplotlib.backends.backend_tkagg"] = agg
    return True


# ---------------------------------------------------------------------------
# Loading the repository
# ---------------------------------------------------------------------------
def _import_file(path, modname):
    spec = importlib.util.spec_from_file_location(modname, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_defs(path, names, namespace, cut_before=None):
    """Execute only selected top-level classes/functions of a repo file.
    Used for (a) CE_TO_CSC_plot(tree).py, which has a syntax error further down
    (unclosed `QLabel(` in the GUI part), and (b) Optimize_Voxel_Size.py, to
    avoid requiring PySide6 for one pure-numpy function."""
    with open(path, encoding="utf-8") as fh:
        src = fh.read()
    if cut_before is not None:
        src = src[: src.index(cut_before)]
    tree = ast.parse(src)
    body = [n for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    missing = set(names) - {n.name for n in body}
    if missing:
        raise ImportError(f"{os.path.basename(path)}: not found {sorted(missing)}")
    exec(compile(ast.Module(body=body, type_ignores=[]), path, "exec"), namespace)
    return namespace


class SOIRepo:
    """Holds the repo functions. Create once, reuse for many crowns."""

    def __init__(self, repo_dir, verbose=True):
        self.repo_dir = os.path.abspath(repo_dir)
        self.verbose = verbose
        self.tk_stubbed = _install_tk_stub_if_missing()
        p = lambda f: os.path.join(self.repo_dir, f)

        self.PSR = _import_file(p("PSR_TO_Volume.py"), "soi_PSR_TO_Volume")
        self.CESC = _import_file(p("CESC_TO_SOI.py"), "soi_CESC_TO_SOI")
        self.ND = _import_file(p("Normalized_Density.py"), "soi_Normalized_Density")
        self.SOI = _import_file(p("Calculating_the_SOI.py"), "soi_Calculating_the_SOI")

        import laspy
        from scipy.stats import gaussian_kde
        ce_ns = {"np": np, "laspy": laspy, "gaussian_kde": gaussian_kde}
        _load_defs(p("CE_TO_CSC_plot(tree).py"), ["CanopyEntropyCalculator"], ce_ns,
                   cut_before="class EntropyWorker")
        self.CanopyEntropyCalculator = ce_ns["CanopyEntropyCalculator"]

        vox_ns = {"np": np}
        _load_defs(p("Optimize_Voxel_Size.py"), ["voxel_volume"], vox_ns)
        self.voxel_volume = vox_ns["voxel_volume"]

    def log(self, msg):
        if self.verbose:
            print(msg, flush=True)


_REPO_CACHE = {}


def load_repo(repo_dir, verbose=True):
    key = os.path.abspath(repo_dir)
    if key not in _REPO_CACHE:
        _REPO_CACHE[key] = SOIRepo(key, verbose=verbose)
    _REPO_CACHE[key].verbose = verbose
    return _REPO_CACHE[key]


# ---------------------------------------------------------------------------
# GLUE: alpha-complex geometry (3D-ASV Steps 2-4), vectorised
# ---------------------------------------------------------------------------
_FACES = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])


def _circumradius(P):
    """P: (m,4,3) tetra vertices -> (m,) circumradius (inf if degenerate)."""
    a = P[:, 0]
    A = P[:, 1:] - a[:, None, :]
    b = 0.5 * np.einsum("mij,mij->mi", A, A)
    det = np.linalg.det(A)
    R = np.full(len(P), np.inf)
    ok = np.abs(det) > 1e-12
    c = np.linalg.solve(A[ok], b[ok][..., None])[..., 0]
    R[ok] = np.linalg.norm(c, axis=1)
    return R, np.abs(det) / 6.0


class _AlphaComplex:
    def __init__(self, pts):
        from scipy.spatial import Delaunay
        self.upts, self.inv = np.unique(pts, axis=0, return_inverse=True)
        self.inv = self.inv.ravel()
        tri = Delaunay(self.upts)
        self.simp = tri.simplices
        P = self.upts[self.simp]
        self.R, self.vol = _circumradius(P)
        f = np.sort(self.simp[:, _FACES].reshape(-1, 3), axis=1)
        self.faces, self.face_id = np.unique(f, axis=0, return_inverse=True)
        self.face_id = self.face_id.ravel()
        v = self.upts[self.faces]
        self.face_area = 0.5 * np.linalg.norm(
            np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1)

    def kept(self, alpha):
        return self.R < alpha  # same strict rule as the alphashape package

    def surface_area(self, alpha):
        k = self.kept(alpha)
        cnt = np.bincount(self.face_id.reshape(-1, 4)[k].ravel(),
                          minlength=len(self.faces))
        return float(self.face_area[cnt == 1].sum())  # boundary faces, Eq. 1

    def volume(self, alpha):
        return float(self.vol[self.kept(alpha)].sum())

    def outside_points_mask(self, alpha):
        """Eq. 3-4: True for points that are NOT a vertex of any kept
        tetrahedron, i.e. strictly outside the alpha solid (D > 0)."""
        used = np.zeros(len(self.upts), bool)
        used[self.simp[self.kept(alpha)].ravel()] = True
        return ~used[self.inv]


# ---------------------------------------------------------------------------
# Main entry point: one crown -> SOI components
# ---------------------------------------------------------------------------
def compute_soi_components(
    las_path,
    repo_dir,
    n_unit=None,
    plot_mean_intensity=None,
    poisson_depth=8,
    poisson_scale=1.1,
    poisson_density_threshold=0.01,
    alpha_max=10.0,
    alpha_min=0.05,
    alpha_step=0.05,
    voxel_size=0.02,
    kde_bandwidth_factor=0.2,
    kde_pixel_size=0.1,
    out_dir=None,
    save_plots=False,
    verbose=True,
):
    """Compute the SOI components (A=rho_O, B=mu_O, H, C=phi_O) for one crown.

    las_path            .las/.laz file holding ONE segmented crown (leaves +
                        fine branches, trunk removed), coordinates in metres.
    n_unit              plot-level reference point density (pts/m3) for Eq. 6.
                        None -> rho_O and SOI are returned as None.
    plot_mean_intensity mean intensity of all points in the plot (I-bar, Eq. 7).
                        None -> mu_O and SOI are returned as None. (Using the
                        crown's own mean would make mu_O exactly 0.)
    """
    import laspy
    import pandas as pd

    repo = load_repo(repo_dir, verbose=verbose)
    log = repo.log
    las_path = os.path.abspath(las_path)
    tree_id = os.path.splitext(os.path.basename(las_path))[0]
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    # -- read (repo reader for xyz; intensity read alongside) -----------------
    nd_stub = _make_stub(log)
    pts_raw = repo.ND.PointCloudDensityApp.read_las_file(nd_stub, las_path)
    las = laspy.read(las_path)
    intensity = np.asarray(las.intensity, dtype=np.float64)
    N = int(len(pts_raw))
    if N < 10:
        raise ValueError(f"{tree_id}: only {N} points")
    # Shift to a local origin. Qhull (used by scipy Delaunay and therefore by
    # the alphashape package in CESC_TO_SOI.py) breaks down on projected
    # coordinates such as UTM/SWEREF99 (~1e6 m): with raw coordinates a 24k-pt
    # crown gave 462 tetrahedra instead of ~158k. Every quantity computed here
    # is translation-invariant, so centring changes nothing else.
    origin = pts_raw.mean(axis=0)
    pts = pts_raw - origin

    # -- Step 1 (repo): Poisson surface reconstruction -> S_SR ---------------
    log("[1/6] Poisson surface reconstruction (PSR_TO_Volume.py)")
    tmp = tempfile.mkdtemp(prefix="soi_psr_")
    try:
        hdr = laspy.LasHeader(point_format=las.header.point_format,
                              version=las.header.version)
        hdr.offsets = np.zeros(3)
        hdr.scales = las.header.scales
        local = laspy.LasData(hdr)
        local.x, local.y, local.z = pts[:, 0], pts[:, 1], pts[:, 2]
        local.write(os.path.join(tmp, tree_id + ".las"))
        psr = _make_stub(log, input_folder=tmp, depth=int(poisson_depth),
                         scale=float(poisson_scale), linear_fit=False, n_threads=-1,
                         density_threshold=float(poisson_density_threshold))
        psr.results, psr.current_mesh = [], None
        psr.read_las_file = types.MethodType(repo.PSR.PoissonReconstructionTool.read_las_file, psr)
        psr.calculate_surface_area = types.MethodType(repo.PSR.PoissonReconstructionTool.calculate_surface_area, psr)
        psr.calculate_volume = types.MethodType(repo.PSR.PoissonReconstructionTool.calculate_volume, psr)
        psr.update_table = lambda *a, **k: None
        repo.PSR.PoissonReconstructionTool.process_files(psr)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if not psr.results:
        raise RuntimeError(f"{tree_id}: Poisson reconstruction failed")
    S_SR = float(psr.results[0]["surface_area"])
    if out_dir and psr.current_mesh is not None:
        import open3d as o3d
        o3d.io.write_triangle_mesh(os.path.join(out_dir, f"{tree_id}_poisson.ply"), psr.current_mesh)

    # -- Steps 2-3 (GLUE): alpha search --------------------------------------
    log("[2/6] Alpha search: alpha_opt = argmin |S_alpha - S_SR|")
    ac = _AlphaComplex(pts)
    alphas = np.round(np.arange(alpha_max, alpha_min - 1e-9, -alpha_step), 6)
    S_alpha = np.array([ac.surface_area(a) for a in alphas])
    f = np.abs(S_alpha - S_SR)
    i_opt = int(np.argmin(f))  # first (largest) alpha on ties
    alpha_opt = float(alphas[i_opt])
    curve = pd.DataFrame({"alpha": alphas, "S_alpha": S_alpha, "abs_diff": f})
    if out_dir:
        curve.to_csv(os.path.join(out_dir, f"{tree_id}_alpha_search.csv"), index=False)
    rel_err = float(f[i_opt] / S_SR)
    if i_opt in (0, len(alphas) - 1):
        log(f"  WARNING: alpha_opt={alpha_opt} is at the edge of the search range")
    if rel_err > 0.10:
        log(f"  WARNING: no alpha reproduces S_SR (best |S_alpha-S_SR|/S_SR = "
            f"{rel_err:.0%}); check poisson_depth / point density")

    # -- Step 4 (GLUE + repo voxel_volume): V_optimal -------------------------
    log("[3/6] Crown volume V_optimal = V_alpha + V_voxel")
    V_alpha = ac.volume(alpha_opt)
    outside = ac.outside_points_mask(alpha_opt)
    n_out = int(outside.sum())
    V_voxel = float(repo.voxel_volume(pts[outside], voxel_size)) if n_out else 0.0
    V_opt = V_alpha + V_voxel

    # -- CESC (repo): non-manifold vertices of the alpha shape ---------------
    log("[4/6] Crown edge structural complexity (CESC_TO_SOI.py)")
    ce_stub = _make_stub(log)
    alpha_lib = 1.0 / alpha_opt  # alphashape package uses 1/radius
    mesh = repo.CESC.AlphaShapeApp.generate_alpha_shape(ce_stub, pts, alpha_lib)
    if mesh is None:
        raise RuntimeError(f"{tree_id}: alpha shape failed")
    nm = repo.CESC.AlphaShapeApp.extract_non_manifold_vertices(ce_stub, mesh)
    n_critical = int(len(nm))
    phi_O = n_critical / N
    if out_dir:
        try:
            mesh.export(os.path.join(out_dir, f"{tree_id}_alpha_shape.ply"))
        except Exception as e:  # pragma: no cover
            log(f"  could not save alpha shape: {e}")
        if save_plots:
            repo.CESC.AlphaShapeApp.visualize_results(ce_stub, pts, mesh, nm, tree_id,
                                                      alpha_lib, out_dir)

    # -- Crown entropy (repo) -------------------------------------------------
    log("[5/6] Crown entropy (CE_TO_CSC_plot(tree).py)")
    calc = repo.CanopyEntropyCalculator(bandwidth_factor=kde_bandwidth_factor,
                                        pixel_size=kde_pixel_size,
                                        max_grid_points=300000, logger=log)
    ce_xy, ce_xz, ce_yz, H = calc.calculate_canopy_entropy(pts)

    # -- Density / intensity terms (GLUE, Eqs. 6-7) + repo density metrics ----
    log("[6/6] Normalised density and intensity, SOI")
    rho_O = N / (float(n_unit) * V_opt) if n_unit else None
    if plot_mean_intensity:
        Ib = float(plot_mean_intensity)
        mu_O = float(np.sum(intensity - Ib) / (N * Ib * V_opt))
    else:
        mu_O = None
    raw_d, local_d, vox_d = repo.ND.PointCloudDensityApp.calculate_density_metrics(
        nd_stub, pts, 0.5, 50)

    res = {
        "TreeID": tree_id, "N_crown": N,
        "origin_x": float(origin[0]), "origin_y": float(origin[1]),
        "origin_z": float(origin[2]),  # saved .ply meshes are in local coords
        "S_SR": S_SR, "alpha_opt": alpha_opt, "S_alpha_opt": float(S_alpha[i_opt]),
        "alpha_match_rel_error": rel_err,
        "V_alpha": V_alpha, "n_points_outside_alpha": n_out,
        "V_voxel": V_voxel, "V_optimal": V_opt,
        "density_crown": N / V_opt, "mean_intensity_crown": float(intensity.mean()),
        "n_unit": n_unit, "plot_mean_intensity": plot_mean_intensity,
        "n_critical": n_critical,
        "CE_XY": ce_xy, "CE_XZ": ce_xz, "CE_YZ": ce_yz,
        "A": rho_O, "B": mu_O, "H": float(H), "C": phi_O,
        "ND_raw_density": float(raw_d), "ND_local_density": float(local_d),
        "ND_voxel_density": float(vox_d),
    }
    res.update(combine_soi(rho_O, mu_O, H, phi_O, repo_dir))
    if out_dir:
        pd.DataFrame([res]).to_csv(os.path.join(out_dir, f"{tree_id}_soi.csv"), index=False)
    log(f"Done {tree_id}: V_optimal={V_opt:.3f} m3, alpha_opt={alpha_opt}, "
        f"H={H:.4f}, C={phi_O:.5f}")
    return res


_SOI_MOD = {}


def _is_missing(v):
    return v is None or (isinstance(v, float) and v != v)


def combine_soi(A, B, H, C, repo_dir):
    """Calculating_the_SOI.calculate_soi_indicators, as in the repo.
    Note the repo's SOI_log sums |ln x| (paper Eq. 12 has plain ln x)."""
    keys = ("SOI_sum", "SOI_multiply", "SOI_log", "SOI_exp")
    if any(_is_missing(v) for v in (A, B, H, C)):
        return {k: None for k in keys}
    import pandas as pd
    key = os.path.abspath(repo_dir)
    if key not in _SOI_MOD:  # light import: pandas/numpy only
        _SOI_MOD[key] = _import_file(os.path.join(key, "Calculating_the_SOI.py"),
                                     "soi_Calculating_the_SOI")
    out = _SOI_MOD[key].calculate_soi_indicators(
        pd.Series({"A": float(A), "B": float(B), "H": float(H), "C": float(C)}))
    return {k: (None if pd.isna(out[k]) else float(out[k])) for k in keys}


# ---------------------------------------------------------------------------
# Command line (used by soi_main.R, which runs Python as a separate process)
#   python soi_main.py crown  tree.las [--n_unit ..] [--csv_out res.csv]
#   python soi_main.py combine in.csv out.csv     (columns A, B, H, C)
#   python soi_main.py check                      (test imports)
# ---------------------------------------------------------------------------
def _cli(argv=None):
    import argparse
    import json
    argv = list(sys.argv[1:] if argv is None else argv)
    here = os.path.dirname(os.path.abspath(__file__))
    if argv and argv[0] not in ("crown", "combine", "check"):
        argv.insert(0, "crown")  # old style: python soi_main.py tree.las
    ap = argparse.ArgumentParser(description="SOI (Zhao et al. 2026) headless driver")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("crown", help="SOI components for one crown")
    c.add_argument("las")
    c.add_argument("--repo", default=here)
    c.add_argument("--n_unit", type=float)
    c.add_argument("--plot_mean_intensity", type=float)
    c.add_argument("--poisson_depth", type=int, default=8)
    c.add_argument("--poisson_scale", type=float, default=1.1)
    c.add_argument("--poisson_density_threshold", type=float, default=0.01)
    c.add_argument("--alpha_max", type=float, default=10.0)
    c.add_argument("--alpha_min", type=float, default=0.05)
    c.add_argument("--alpha_step", type=float, default=0.05)
    c.add_argument("--voxel_size", type=float, default=0.02)
    c.add_argument("--kde_bandwidth_factor", type=float, default=0.2)
    c.add_argument("--kde_pixel_size", type=float, default=0.1)
    c.add_argument("--out_dir")
    c.add_argument("--save_plots", action="store_true")
    c.add_argument("--quiet", action="store_true")
    c.add_argument("--json_out", help="write result here instead of stdout")
    c.add_argument("--csv_out", help="also write the result as a one-row CSV")

    m = sub.add_parser("combine", help="repo SOI formulas on a CSV with A,B,H,C")
    m.add_argument("in_csv")
    m.add_argument("out_csv")
    m.add_argument("--repo", default=here)

    k = sub.add_parser("check", help="test that all dependencies import")
    k.add_argument("--repo", default=here)

    a = ap.parse_args(argv)
    if a.cmd == "check":
        import importlib
        for mod in ("numpy", "scipy", "pandas", "laspy", "open3d", "trimesh",
                    "alphashape", "sklearn", "matplotlib"):
            importlib.import_module(mod)
            print("ok", mod, flush=True)
        load_repo(a.repo, verbose=False)
        print("ok repo", flush=True)
        return
    if a.cmd == "combine":
        import pandas as pd
        df = pd.read_csv(a.in_csv)
        soi = pd.DataFrame([combine_soi(r.A, r.B, r.H, r.C, a.repo)
                            for r in df.itertuples()])
        pd.concat([df.drop(columns=[x for x in soi.columns if x in df]), soi],
                  axis=1).to_csv(a.out_csv, index=False)
        return
    kw = {k_: getattr(a, k_) for k_ in (
        "n_unit", "plot_mean_intensity", "poisson_depth", "poisson_scale",
        "poisson_density_threshold", "alpha_max", "alpha_min", "alpha_step",
        "voxel_size", "kde_bandwidth_factor", "kde_pixel_size", "out_dir",
        "save_plots")}
    r = compute_soi_components(a.las, a.repo, verbose=not a.quiet, **kw)
    js = json.dumps(r, indent=2, default=str)
    if a.csv_out:
        import pandas as pd
        pd.DataFrame([r]).to_csv(a.csv_out, index=False)
    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8") as fh:
            fh.write(js)
    elif not a.csv_out:
        print(js)


if __name__ == "__main__":
    _cli()
