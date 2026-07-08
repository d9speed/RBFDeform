"""Pure-numpy RBF displacement field solver (no bpy dependency).

Fits a smooth displacement field f: R^3 -> R^3 from sparse samples
(source vertices + their shape key offsets) and evaluates it at arbitrary
points (target vertices). Design goals:

- Deterministic (no RNG) so operator redo (F9) reproduces results exactly.
- Linear polynomial term: affine deformations are reproduced exactly and
  extrapolation far from samples degrades to the affine fit (no explosion).
- Displacement (not position) regression: Tikhonov regularization pulls
  toward "no extra deformation", which is the intuitive smoothing behavior.
- Farthest point sampling + error-driven refinement keeps center counts low
  without depending on vertex order.
- All coordinates are normalized by the sample cloud's bounding size before
  solving, so tunables are scene-scale independent.
"""

import numpy as np

KERNELS = ('BIHARMONIC', 'TRIHARMONIC', 'WENDLAND')

_EPS = 1e-12


def _pairwise_sq_dist(a, b):
    """Squared euclidean distances, shape (len(a), len(b)). Memory: n*m floats."""
    aa = np.einsum('ij,ij->i', a, a)[:, None]
    bb = np.einsum('ij,ij->i', b, b)[None, :]
    d2 = aa + bb - 2.0 * (a @ b.T)
    np.maximum(d2, 0.0, out=d2)
    return d2


def _kernel_values(sq_dist, kernel, radius):
    """Apply RBF kernel to a squared-distance matrix in place where possible."""
    if kernel == 'BIHARMONIC':
        # phi(r) = r. Scale-invariant, parameter-free, minimizes biharmonic
        # energy in 3D. The safe default.
        return np.sqrt(sq_dist)
    if kernel == 'TRIHARMONIC':
        # phi(r) = r^3. Stiffer/smoother interpolant, still parameter-free.
        r = np.sqrt(sq_dist)
        return r * r * r
    if kernel == 'WENDLAND':
        # Beckert-Wendland C2, compact support. Positive definite, so the
        # system is well conditioned; influence strictly limited to radius.
        r = np.sqrt(sq_dist)
        t = r / max(radius, _EPS)
        np.minimum(t, 1.0, out=t)
        omt = 1.0 - t
        omt *= omt
        omt *= omt  # (1-t)^4
        return omt * (4.0 * t + 1.0)
    raise ValueError(f"unknown kernel {kernel!r}")


def farthest_point_sampling(points, count, first=0, init_dist=None, bias=None):
    """Greedy farthest point sampling. Deterministic.

    points:    (n, 3)
    count:     number of samples to pick
    first:     index of the first pick (ignored when init_dist is given)
    init_dist: (n,) squared distances to pre-existing centers; when given the
               first pick is the farthest/most-biased point from those.
    bias:      (n,) optional non-negative weights multiplied into the
               selection score (e.g. residual error for refinement).
    Returns int64 indices, possibly fewer than `count` if points run out.
    """
    n = len(points)
    if n <= count and init_dist is None and bias is None:
        return np.arange(n, dtype=np.int64)

    selected = np.empty(min(count, n), dtype=np.int64)
    if init_dist is not None:
        dist = init_dist.astype(np.float64, copy=True)
        score = dist * bias if bias is not None else dist
        cur = int(np.argmax(score))
        if score[cur] <= 0.0:
            return selected[:0]
    else:
        dist = np.full(n, np.inf)
        cur = int(first)

    num = 0
    for i in range(len(selected)):
        selected[i] = cur
        num = i + 1
        delta = points - points[cur]
        d2 = np.einsum('ij,ij->i', delta, delta)
        np.minimum(dist, d2, out=dist)
        score = dist * bias if bias is not None else dist
        cur = int(np.argmax(score))
        if score[cur] <= 0.0:
            break  # every remaining point coincides with a center
    return selected[:num]


def _solve_lsq(pn, dn_flat, centers, kernel, radius, lam_ratio, use_poly=True):
    """Ridge-regularized least squares over ALL samples, RBF basis at centers.

    minimize ||G w + P c - d||^2 + lam ||w||^2      (poly coeffs c are free)

    Fitting every sample against m << n basis functions is what makes
    'smoothing' behave: noise is averaged out by the overdetermined system
    and lam controls the stiffness, instead of merely detuning an
    interpolation through noisy center values. Normal equations are built
    chunked so the (n, m) design matrix never materializes whole.

    With use_poly=False the polynomial term is dropped entirely (weights
    only). Required for compactly supported kernels, where a global affine
    term would leak deformation outside the support radius.

    pn:      (n, 3) all normalized sample positions
    dn_flat: (n, 3K) normalized displacements
    centers: (m, 3)
    Returns (weights (m, 3K), poly (4, 3K); poly is zero when use_poly=False).
    """
    m = len(centers)
    k3 = dn_flat.shape[1]
    GtG = np.zeros((m, m))
    GtP = np.zeros((m, 4))
    PtP = np.zeros((4, 4))
    Gtd = np.zeros((m, k3))
    Ptd = np.zeros((4, k3))

    # NOTE: everything here stays float64. The normal equations square the
    # condition number, and float32 GEMM accumulation error (~1e-5 relative
    # over 10k-row inner products) destroys the solve entirely — measured,
    # not theoretical. float32 also gains nothing: numpy's BLAS-less GEMM
    # is not vectorized enough to run narrower types faster.
    #
    # The kernel block is built center-major: `Gm @ Gm.T` runs ~2x faster
    # than `G.T @ G` in the BLAS-less GEMM (contiguous accumulation rows).
    n = len(pn)
    chunk = max(1024, int(8_000_000 // max(m, 1)))
    for i in range(0, n, chunk):
        block = pn[i:i + chunk]
        Gm = _kernel_values(_pairwise_sq_dist(centers, block), kernel, radius)
        d = dn_flat[i:i + chunk]
        GtG += Gm @ Gm.T
        Gtd += Gm @ d
        if use_poly:
            P = np.empty((len(block), 4))
            P[:, 0] = 1.0
            P[:, 1:] = block
            GtP += Gm @ P
            PtP += P.T @ P
            Ptd += P.T @ d

    # lam scales with the normal matrix spectrum -> consistent across
    # kernels, sample counts and center counts.
    diag_mean = float(np.trace(GtG)) / max(m, 1)
    GtG[np.diag_indices(m)] += lam_ratio * max(diag_mean, _EPS)

    if not use_poly:
        sol = _scaled_solve(GtG, Gtd)
        return sol, np.zeros((4, k3))

    # Pre-fit the affine part alone (tiny, well-conditioned system) so the
    # big solve only handles the residual. Algebraically equivalent, but it
    # keeps affine deformations exact regardless of the conditioning of the
    # full normal equations.
    try:
        c_pre = np.linalg.solve(PtP + np.eye(4) * _EPS, Ptd)
    except np.linalg.LinAlgError:
        c_pre, *_ = np.linalg.lstsq(PtP, Ptd, rcond=None)
    Gtd -= GtP @ c_pre
    Ptd = Ptd - PtP @ c_pre

    H = np.zeros((m + 4, m + 4))
    H[:m, :m] = GtG
    H[:m, m:] = GtP
    H[m:, :m] = GtP.T
    H[m:, m:] = PtP
    rhs = np.concatenate([Gtd, Ptd], axis=0)

    sol = _scaled_solve(H, rhs)
    return sol[:m], sol[m:] + c_pre


def _scaled_solve(H, rhs):
    """Solve H x = rhs with in-place Jacobi (diagonal) scaling.

    Polynomial columns live on a different scale than kernel columns, which
    otherwise wrecks the condition number. In-place to avoid duplicating the
    (potentially large) matrix.
    """
    d = np.sqrt(np.abs(np.diagonal(H)))
    d = np.where(d < _EPS, 1.0, d)
    H /= d[:, None]
    H /= d[None, :]
    rhs_s = rhs / d[:, None]
    try:
        sol = np.linalg.solve(H, rhs_s)
    except np.linalg.LinAlgError:
        sol, *_ = np.linalg.lstsq(H, rhs_s, rcond=None)
    sol /= d[:, None]
    return sol


class RBFField:
    """Displacement field fitted from source points; callable on target points."""

    def __init__(self, centers, weights, poly, kernel, radius, origin, scale, num_keys):
        self._centers = centers      # (m, 3) normalized
        self._weights = weights      # (m, 3K)
        self._poly = poly            # (4, 3K)
        self._kernel = kernel
        self._radius = radius        # normalized space
        self._origin = origin        # (3,)
        self._scale = scale          # float
        self._num_keys = num_keys
        self.residual_max = 0.0      # world units, over fit samples
        self.residual_rms = 0.0

    @property
    def num_centers(self):
        return len(self._centers)

    @classmethod
    def fit(cls, points, displacements, *, kernel='BIHARMONIC', max_centers=1500,
            smoothing=0.0, radius_factor=4.0, mirror_x=False, refine=True,
            normals=None, offset_factor=0.5, progress=None):
        """Fit a displacement field.

        points:        (n, 3) source sample positions (world space)
        displacements: (K, n, 3) per-key displacements at those positions
        kernel:        see KERNELS
        max_centers:   RBF center budget; actual count may be lower
        smoothing:     0..1 artist-facing smoothing (Tikhonov regularization)
        radius_factor: WENDLAND support radius as a multiple of the mean
                       nearest-neighbor center spacing
        mirror_x:      duplicate samples mirrored over X (symmetric sources)
        refine:        spend part of the budget on a second error-driven pass
        normals:       (n, 3) optional unit surface normals. When given, each
                       sample is repeated at +/- a small normal offset with
                       the same displacement (off-surface constraints). This
                       makes the field carry the surface deformation straight
                       outward, which is what a garment floating slightly off
                       the body should receive. Centers stay on the surface,
                       so only the (cheap) data side of the LSQ grows.
        offset_factor: off-surface offset as a fraction of the mean center
                       spacing
        progress:      optional callable(fraction 0..1) for UI feedback
        """
        if progress is None:
            progress = lambda x: None  # noqa: E731
        points = np.asarray(points, dtype=np.float64)
        displacements = np.asarray(displacements, dtype=np.float64)
        if displacements.ndim == 2:
            displacements = displacements[None]
        num_keys, n, _ = displacements.shape
        if len(points) != n:
            raise ValueError("points/displacements length mismatch")
        if n < 4:
            raise ValueError("need at least 4 sample points")
        if kernel not in KERNELS:
            raise ValueError(f"unknown kernel {kernel!r}")
        if normals is not None:
            normals = np.asarray(normals, dtype=np.float64)
            if len(normals) != n:
                raise ValueError("points/normals length mismatch")

        if mirror_x:
            # Mirror across world X=0 BEFORE normalization (the normalized
            # cloud is re-centered, so its own X=0 is not the world mirror).
            flip = np.array([-1.0, 1.0, 1.0])
            keep = np.abs(points[:, 0]) > 1e-9  # skip seam verts
            points = np.concatenate([points, points[keep] * flip], axis=0)
            displacements = np.concatenate(
                [displacements, displacements[:, keep] * flip], axis=1)
            if normals is not None:
                normals = np.concatenate([normals, normals[keep] * flip], axis=0)
            n = len(points)

        # Normalize into a unit-ish cloud. Tunables become scale independent.
        origin = points.mean(axis=0)
        extent = float(np.linalg.norm(np.ptp(points, axis=0)))  # ndarray.ptp is gone in numpy 2.x
        scale = extent if extent > _EPS else 1.0
        pn = (points - origin) / scale
        dn = displacements / scale

        dn_flat = np.ascontiguousarray(dn.transpose(1, 0, 2).reshape(n, num_keys * 3))

        # Total displacement magnitude per sample; the biggest mover seeds FPS
        # so the deforming region is always represented.
        move = np.linalg.norm(dn, axis=2).max(axis=0)  # (n,)
        first = int(np.argmax(move))

        budget = max(8, min(int(max_centers), n))

        # Cap FPS cost on dense meshes: the candidate pool only needs a few
        # times the center budget's spatial resolution.
        pool_cap = min(40000, max(20 * budget, 8000))
        if n > pool_cap:
            stride = int(np.ceil(n / pool_cap))
            pool = np.arange(0, n, stride, dtype=np.int64)
            pool = np.unique(np.append(pool, first))  # keep sorted for searchsorted
        else:
            pool = np.arange(n, dtype=np.int64)
        # With refinement the first solve is only a scout pass: a third of
        # the budget locates the residual hot spots, and GEMM cost scales
        # with centers^2 so the scout adds only ~11% overhead.
        m0 = budget if not refine else max(8, budget // 3)
        first_in_pool = int(np.searchsorted(pool, first))
        sel = pool[farthest_point_sampling(pn[pool], m0, first=first_in_pool)]
        progress(0.15)

        # UI smoothing 0..1 -> ridge ratio, cubic for fine control near 0.
        # The 1e-7 floor keeps spurious RBF weights from rounding noise in
        # the normal equations from leaking into far-field extrapolation.
        lam_ratio = float(smoothing) ** 3 * 1e-2 + 1e-7

        # Off-surface constraints: duplicate every sample at +/- h along its
        # normal with the same displacement. Data rows are cheap in the LSQ;
        # centers are not, and they stay on the surface.
        if normals is not None and offset_factor > 0.0:
            # h must track the FINAL center density; sel is only the scout
            # set here, sparser by sqrt(m0/budget) on a surface distribution.
            spacing = _center_spacing(pn[sel]) * float(np.sqrt(len(sel) / budget))
            h = spacing * float(offset_factor)
            nrm = np.linalg.norm(normals, axis=1, keepdims=True)
            unit = np.divide(normals, nrm, out=np.zeros_like(normals),
                             where=nrm > _EPS)
            pn_data = np.concatenate([pn, pn + unit * h, pn - unit * h])
            dn_flat_data = np.concatenate([dn_flat, dn_flat, dn_flat])
        else:
            pn_data, dn_flat_data = pn, dn_flat

        # The ridge LSQ saturates statistically once data rows outnumber
        # centers ~8x; beyond that the normal-equation GEMMs only burn time
        # (production meshes: 100k+ verts x3 for off-surface rows). Stride
        # keeps it deterministic and samples surface/offset blocks evenly.
        max_data_rows = max(8 * budget, 12_000)
        if len(pn_data) > max_data_rows:
            dstride = int(np.ceil(len(pn_data) / max_data_rows))
            pn_data = pn_data[::dstride]
            dn_flat_data = dn_flat_data[::dstride]

        # Residual checks don't need every vertex either: a few times the
        # center resolution is plenty to place refinement centers and to
        # report fit statistics.
        eval_cap = min(40_000, max(20 * budget, 8000))
        if n > eval_cap:
            estride = int(np.ceil(n / eval_cap))
            eval_idx = np.arange(0, n, estride, dtype=np.int64)
        else:
            eval_idx = np.arange(n, dtype=np.int64)
        pn_eval = pn[eval_idx]
        dn_eval = dn_flat[eval_idx]

        field = cls._solve_normalized(pn_data, dn_flat_data, pn[sel], kernel,
                                      radius_factor, lam_ratio,
                                      origin, scale, num_keys)
        progress(0.5)

        if refine and budget > len(sel):
            # Error-driven pass: add centers where the fit misses the samples.
            # Residuals are judged on the surface samples only.
            pred = field._eval_normalized(pn_eval)
            res = pred - dn_eval
            res = np.linalg.norm(
                res.reshape(len(pn_eval), num_keys, 3), axis=2).max(axis=1)
            progress(0.65)
            if float(res.max()) > 1e-9:
                init_d2 = _min_sq_dist_chunked(pn_eval, pn[sel])
                # Floor the bias so zero-residual regions still get coverage:
                # pure residual weighting would starve them entirely (their
                # score is 0) and wreck the field where it is already good.
                bias = 0.15 + 0.85 * (res / res.max())
                extra = farthest_point_sampling(
                    pn_eval, budget - len(sel), init_dist=init_d2, bias=bias)
                if len(extra):
                    sel = np.concatenate([sel, eval_idx[extra]])
                    field = cls._solve_normalized(pn_data, dn_flat_data,
                                                  pn[sel], kernel,
                                                  radius_factor, lam_ratio,
                                                  origin, scale, num_keys)
        progress(0.85)

        # Residual statistics over the evaluation samples, in world units.
        pred = field._eval_normalized(pn_eval)
        res = np.linalg.norm(
            (pred - dn_eval).reshape(len(pn_eval), num_keys, 3), axis=2)
        field.residual_max = float(res.max()) * scale
        field.residual_rms = float(np.sqrt((res * res).mean())) * scale
        progress(1.0)
        return field

    @classmethod
    def _solve_normalized(cls, pn_data, dn_flat_data, centers, kernel,
                          radius_factor, lam_ratio, origin, scale, num_keys):
        radius = 1.0
        # Compact support: no polynomial term, or deformation would leak
        # beyond the support radius ("Local" must leave distant areas alone).
        use_poly = kernel != 'WENDLAND'
        if kernel == 'WENDLAND':
            radius = max(_center_spacing(centers) * float(radius_factor), _EPS)
        weights, poly = _solve_lsq(pn_data, dn_flat_data, centers, kernel,
                                   radius, lam_ratio, use_poly=use_poly)
        return cls(centers, weights, poly, kernel, radius, origin, scale, num_keys)

    def _eval_normalized(self, pn):
        """Evaluate at normalized points, chunked. Returns (len(pn), 3K)."""
        m = len(self._centers)
        out = np.empty((len(pn), self._weights.shape[1]))
        chunk = max(1024, int(8_000_000 // max(m, 1)))
        for i in range(0, len(pn), chunk):
            block = pn[i:i + chunk]
            G = _kernel_values(_pairwise_sq_dist(block, self._centers),
                               self._kernel, self._radius)
            out[i:i + chunk] = G @ self._weights
            out[i:i + chunk] += self._poly[0]
            out[i:i + chunk] += block @ self._poly[1:]
        return out

    def __call__(self, points):
        """Evaluate displacements at world-space points. Returns (K, len, 3)."""
        points = np.asarray(points, dtype=np.float64)
        pn = (points - self._origin) / self._scale
        flat = self._eval_normalized(pn) * self._scale
        q = len(points)
        return np.ascontiguousarray(
            flat.reshape(q, self._num_keys, 3).transpose(1, 0, 2))


def _min_sq_dist_chunked(points, centers, budget=8_000_000):
    """Min squared distance from each point to the center set, chunked."""
    out = np.empty(len(points))
    chunk = max(1024, int(budget // max(len(centers), 1)))
    for i in range(0, len(points), chunk):
        out[i:i + chunk] = _pairwise_sq_dist(points[i:i + chunk], centers).min(axis=1)
    return out


def _center_spacing(centers):
    """Mean nearest-neighbor distance of the center set."""
    if len(centers) < 2:
        return 1.0
    d2 = _pairwise_sq_dist(centers, centers)
    np.fill_diagonal(d2, np.inf)
    spacing = float(np.sqrt(d2.min(axis=1)).mean())
    return spacing if np.isfinite(spacing) and spacing > _EPS else 1.0
