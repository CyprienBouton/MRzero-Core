"""Execute a phase distribution graph on the unique voxel types of a phantom.

Voxels do not interact in :func:`execute_graph`: the magnetization of a state
in a voxel only depends on the voxel's T1, T2, T2', D, B0 and B1 (and on the
initial magnetization). The voxel position, PD and coil sensitivity only enter
linearly when the signal is measured::

    signal(e) = sum_states sum_voxels A_state(e, params_v) * w_v * exp(-2 pi i k_e . r_v)

with ``w_v = |PD_v| * coil_sens_v``. Voxels that share their parameters
("classes") therefore share ``A`` and the signal can be written as::

    signal(e) = sum_states sum_classes A_state(e, class) * S_class(k_e)
    S_class(k) = sum_{v in class} w_v * exp(-2 pi i k . r_v)

The graph is executed on one "voxel" per class (a few instead of millions)
and ``S_class`` is evaluated for the measured k-space positions, either
exactly (dense sum over the voxels) or with a type-2 NUFFT when the voxels lie
on the phantom grid (``voxel_pos = affine @ index``). The FFT of the class
images is computed once and only the Kaiser-Bessel interpolation is done for
every repetition, so the cost per repetition no longer depends on the number
of voxels.
"""
from __future__ import annotations
import math
import time

import numpy as np
import torch
from tqdm.auto import tqdm

from ..sequence import Sequence
from ..phantom.sim_data import SimData
from .pre_pass import Graph


#: Maps that :class:`DynamicSimData` stores per frame
_TISSUE_MAPS = ("T1", "T2", "T2dash", "D", "B0")


def _map_frames(data: SimData, key: str) -> torch.Tensor:
    """(frames, voxels) view of a tissue map; one frame for static data.

    A dynamic map whose frames are all identical is reduced to one frame, so
    that it adds a single column to the class key.
    """
    m = getattr(data, key)
    if not getattr(data, "is_dynamic", False):
        return m.reshape(1, -1)
    if bool((m == m[:1]).all()):
        return m[:1]
    return m


def unique_voxel_classes(data: SimData,
                         initial_mag: torch.Tensor | None = None
                         ) -> tuple[torch.Tensor, torch.Tensor]:
    """Group the voxels of ``data`` by their simulation parameters.

    Two voxels are in the same class if T1, T2, T2', D, B0, every B1 channel
    (and the initial magnetization, if given) are exactly equal. For dynamic
    data (:class:`DynamicSimData`) the maps must be equal in every frame, so
    that all voxels of a class have the same time course.

    Returns
    -------
    params : torch.Tensor
        (classes, columns) float64 tensor, one row per class. Columns: the
        frames of T1, T2, T2', D, B0 (one column each for static data, see
        :func:`_map_frames` for dynamic data), Re(B1), Im(B1)
        [, Re(mag0), Im(mag0)]
    inverse : torch.Tensor
        (voxels, ) class index of every voxel
    """
    cols = [f for key in _TISSUE_MAPS for f in _map_frames(data, key)]
    B1 = data.B1.reshape(data.B1.shape[0], -1)
    cols += [B1.real[i] for i in range(B1.shape[0])]
    cols += [B1.imag[i] for i in range(B1.shape[0])]
    if initial_mag is not None:
        initial_mag = torch.as_tensor(initial_mag, device=data.device)
        cols += [initial_mag.real, initial_mag.imag]
    key = torch.stack([c.to(torch.float64) for c in cols], 1)
    params, inverse = torch.unique(key, dim=0, return_inverse=True)
    return params, inverse


class DenseClassSum:
    """Exact ``S[c, coil, p] = sum_{v in c} w[v, coil] exp(-2 pi i k_p . r_v)``."""

    def __init__(self, voxel_pos, inverse, class_count, weights,
                 max_elements=2**25):
        self.pos = voxel_pos
        self.inverse = inverse
        self.class_count = class_count
        self.weights = weights  # voxels x coils (complex)
        self.max_elements = max_elements

    def __call__(self, k: torch.Tensor) -> torch.Tensor:
        P = k.shape[0]
        coils = self.weights.shape[1]
        dtype = self.weights.dtype
        out = torch.zeros(self.class_count, coils, P, dtype=dtype, device=k.device)
        V = self.pos.shape[0]
        chunk = max(1, self.max_elements // max(P, 1))
        for v0 in range(0, V, chunk):
            pos = self.pos[v0:v0 + chunk].to(k.dtype)
            rot = torch.exp(-2j * np.pi * (k @ pos.T)).to(dtype)  # P x v
            # P x v x coils summed per class: loop over classes present
            w = self.weights[v0:v0 + chunk]
            cls = self.inverse[v0:v0 + chunk]
            for c in torch.unique(cls).tolist():
                sel = cls == c
                out[c] += (rot[:, sel] @ w[sel]).T
        return out


def _kb_beta(width: int, oversampling: float) -> float:
    # Beatty et al. 2005, IEEE TMI 24(6)
    return math.pi * math.sqrt(
        (width / oversampling) ** 2 * (oversampling - 0.5) ** 2 - 0.8
    )


class GridClassSum:
    """Type-2 NUFFT version of :class:`DenseClassSum` for grid phantoms.

    Requires ``voxel_pos = M @ index + t`` with integer indices (``M``, ``t``
    from ``affine``, in mm). The class images (``w`` scattered on the grid,
    divided by the Kaiser-Bessel apodization) are Fourier transformed once on
    an oversampled grid, each call only interpolates them at the requested
    k-space positions.
    """

    def __init__(self, voxel_pos, inverse, class_count, weights, affine,
                 width: int = 6, oversampling: float = 2.0,
                 max_elements: int = 2**25, tol: float = 1e-3):
        device = voxel_pos.device
        self.class_count = class_count
        self.coils = weights.shape[1]
        self.width = int(width)
        self.beta = _kb_beta(self.width, oversampling)
        self.max_elements = max_elements

        M = affine[:3, :3].to(device=device, dtype=torch.float64) / 1000
        t = affine[:3, 3].to(device=device, dtype=torch.float64) / 1000
        idx = torch.linalg.solve(M, (voxel_pos.double() - t).T).T
        idx_r = idx.round()
        err = (idx - idx_r).abs().max().item() if idx.numel() else 0.0
        if err > tol:
            raise ValueError(
                f"voxel positions are not on the affine grid (max index error {err:.2e})"
            )
        lo = idx_r.min(0).values
        hi = idx_r.max(0).values
        L = (hi - lo + 1).long()
        offset = lo + torch.div(L, 2, rounding_mode="floor").double()
        self.dims = [d for d in range(3) if L[d] > 1]
        self.M = M
        self.center = M @ offset + t  # position of the grid center, meters
        j = (idx_r - offset).long()  # centered integer index, voxels x 3

        K = []
        for d in self.dims:
            k_d = 2 * math.ceil(oversampling * int(L[d]) / 2)
            K.append(max(k_d, 2 * self.width))
        self.K = K
        self.shape_info = (L.tolist(), K)

        # Scatter w / apodization on the oversampled grid
        n = class_count * self.coils
        grid_size = int(np.prod(K)) if K else 1
        flat = torch.zeros(voxel_pos.shape[0], dtype=torch.long, device=device)
        deapod = torch.ones(voxel_pos.shape[0], dtype=torch.float64, device=device)
        stride = 1
        for d, K_d in reversed(list(zip(self.dims, K))):
            flat += (j[:, d] % K_d) * stride
            deapod *= self._kb_ft(j[:, d].double() / K_d)
            stride *= K_d
        self.strides = []
        s = 1
        for K_d in reversed(K):
            self.strides.insert(0, s)
            s *= K_d

        # One (class, coil) image at a time: the complex128 FFT of all of
        # them at once would not fit on the GPU for large grids
        self.grid = torch.empty(n, grid_size, dtype=torch.complex64, device=device)
        for c in range(class_count):
            sel = inverse == c
            flat_c = flat[sel]
            for coil in range(self.coils):
                img = torch.zeros(grid_size, dtype=torch.complex128, device=device)
                img.index_add_(0, flat_c, weights[sel, coil].to(torch.complex128) / deapod[sel])
                if K:
                    img = torch.fft.fftn(img.view(*K)).reshape(-1)
                self.grid[c * self.coils + coil] = img
                del img

    def _kb(self, u: torch.Tensor) -> torch.Tensor:
        x = (2 * u / self.width) ** 2
        val = torch.special.i0(self.beta * torch.sqrt((1 - x).clamp(min=0)))
        return torch.where(x <= 1, val, torch.zeros_like(val))

    def _kb_ft(self, xi: torch.Tensor) -> torch.Tensor:
        # Fourier transform of _kb: W sinh(sqrt(b^2 - (pi W xi)^2)) / sqrt(...)
        a = torch.sqrt((self.beta ** 2 - (math.pi * self.width * xi) ** 2).clamp(min=1e-12))
        return self.width * torch.sinh(a) / a

    def __call__(self, k: torch.Tensor) -> torch.Tensor:
        P = k.shape[0]
        n = self.grid.shape[0]
        k = k.to(torch.float64)
        q = k @ self.M  # cycles per index, P x 3
        phase0 = torch.exp(-2j * np.pi * (k @ self.center))  # P
        out = torch.empty(n, P, dtype=torch.complex64, device=k.device)
        if not self.dims:
            out[:] = self.grid[:, :1] * phase0[None, :].to(torch.complex64)
            return out.view(self.class_count, self.coils, P)

        W = self.width
        nb = W ** len(self.dims)
        offsets = torch.arange(W, device=k.device, dtype=torch.float64)
        chunk = max(1, self.max_elements // (nb * n))
        for p0 in range(0, P, chunk):
            qc = q[p0:p0 + chunk]
            flat = torch.zeros(qc.shape[0], 1, dtype=torch.long, device=k.device)
            weight = torch.ones(qc.shape[0], 1, dtype=torch.float64, device=k.device)
            for d, K_d, s in zip(self.dims, self.K, self.strides):
                t = qc[:, d] * K_d
                m = torch.ceil(t - W / 2)[:, None] + offsets[None, :]  # Pc x W
                w_d = self._kb(t[:, None] - m)
                m = m.long() % K_d
                flat = (flat[:, :, None] + (m * s)[:, None, :]).reshape(qc.shape[0], -1)
                weight = (weight[:, :, None] * w_d[:, None, :]).reshape(qc.shape[0], -1)
            vals = self.grid[:, flat.reshape(-1)].view(n, qc.shape[0], nb)
            out[:, p0:p0 + chunk] = (
                (vals * weight.to(torch.complex64)[None]).sum(-1)
                * phase0[p0:p0 + chunk].to(torch.complex64)[None, :]
            )
        return out.view(self.class_count, self.coils, P)


def execute_graph_unique_voxel(graph: Graph,
                               seq: Sequence,
                               data: SimData,
                               min_emitted_signal=1e-2,
                               min_latent_signal=1e-2,
                               print_progress=True,
                               clear_state_mag=True,
                               intitial_mag: torch.Tensor | None = None,
                               spatial_sum: str = "auto",
                               nufft_width: int = 6,
                               nufft_oversampling: float = 2.0,
                               ) -> torch.Tensor:
    """Same as :func:`execute_graph`, simulated on the unique voxel types.

    The voxels are grouped by (T1, T2, T2', D, B0, B1, initial magnetization),
    the graph is executed once per group and the signals of the groups are
    combined with their spatial encoding (see module docstring). The result
    equals :func:`execute_graph` up to float precision (``spatial_sum="dense"``)
    or up to the NUFFT accuracy (``"nufft"``, about 1e-5 relative with the
    default kernel). The speed-up is large when the phantom has few distinct
    tissues, e.g. segmentation based phantoms with B0 = 0 and uniform B1.

    Dynamic data (:class:`DynamicSimData`) is supported: voxels are grouped by
    their whole time course and the T1, T2, T2', D and B0 of every class are
    interpolated per repetition like :meth:`DynamicSimData.get_params`.
    Motion and ``return_mag_adc`` are not supported.

    Parameters
    ----------
    graph, seq, data, min_emitted_signal, min_latent_signal, print_progress,
    clear_state_mag, intitial_mag
        See :func:`execute_graph`.
    spatial_sum: str
        ``"nufft"``: NUFFT of the class images (grid phantoms only),
        ``"dense"``: exact sum over voxels (cost scales with the voxel count),
        ``"auto"``: NUFFT if the voxels lie on the affine grid, else dense.
    nufft_width: int
        Kaiser-Bessel kernel width in grid points (accuracy vs. speed).
    nufft_oversampling: float
        Grid oversampling of the NUFFT (memory: classes * coils * (s * N)^3).

    Returns
    -------
    signal : torch.Tensor
        (ADC samples, coils) simulated signal, as :func:`execute_graph`.
    """
    dynamic = getattr(data, "is_dynamic", False)
    if dynamic:
        data.check_rep_count(len(seq))
    if data.voxel_motion is not None or data.phantom_motion is not None:
        raise NotImplementedError("execute_graph_unique_voxel does not support motion")

    device = data.device
    t_start = time.perf_counter()
    params, inverse = unique_voxel_classes(data, intitial_mag)
    class_count = params.shape[0]
    b1_count = data.B1.shape[0]
    # (frames, classes) per tissue map, same column layout as unique_voxel_classes
    class_frames = {}
    col = 0
    for key in _TISSUE_MAPS:
        n = _map_frames(data, key).shape[0]
        class_frames[key] = params[:, col:col + n].T.float()
        col += n
    B1_all = torch.complex(params[:, col:col + b1_count].T,
                           params[:, col + b1_count:col + 2 * b1_count].T).to(torch.complex64)

    def class_params(rep_index: int) -> list[torch.Tensor]:
        """T1, T2, T2', D, B0 of every class for one repetition."""
        out = []
        for key in _TISSUE_MAPS:
            frames = class_frames[key]
            if frames.shape[0] == 1:
                out.append(frames[0])
                continue
            left = int(data.interp_left[rep_index])
            right = int(data.interp_right[rep_index])
            alpha = float(data.interp_alpha[rep_index])
            if left == right or alpha == 0.0:
                out.append(frames[left])
            elif alpha == 1.0:
                out.append(frames[right])
            else:
                out.append(torch.lerp(frames[left], frames[right], alpha))
        return out

    # PD and coil sensitivity are baked into the spatial weights
    weights = data.coil_sens.t().to(torch.cfloat) * torch.abs(data.PD).unsqueeze(1)
    coil_count = int(weights.shape[1])

    if spatial_sum not in ("auto", "nufft", "dense"):
        raise ValueError(f"Unknown spatial_sum '{spatial_sum}'")
    class_sum = None
    if spatial_sum in ("auto", "nufft"):
        try:
            class_sum = GridClassSum(data.voxel_pos, inverse, class_count, weights,
                                     data.affine, nufft_width, nufft_oversampling)
        except ValueError as e:
            if spatial_sum == "nufft":
                raise
            print(f"execute_graph_unique_voxel: {e}, using the dense sum")
    if class_sum is None:
        class_sum = DenseClassSum(data.voxel_pos, inverse, class_count, weights)
        method = "dense"
    else:
        method = f"nufft (grid {class_sum.shape_info[0]} -> {class_sum.shape_info[1]})"
    if print_progress:
        print(f"execute_graph_unique_voxel: {data.PD.numel()} voxels -> {class_count} "
              f"unique voxels, spatial sum: {method}, "
              f"setup {time.perf_counter() - t_start:.1f} s")

    if seq.normalized_grads:
        grad_scale = torch.where(
            data.size > 0, 1 / data.size, torch.zeros_like(data.size)
        )
    else:
        grad_scale = torch.ones_like(data.size)
    signal: list[torch.Tensor] = []

    if intitial_mag is None:
        graph[0][0].mag = torch.ones(class_count, dtype=torch.cfloat, device=device)
    else:
        graph[0][0].mag = torch.complex(
            params[:, -2], params[:, -1]).to(torch.cfloat)
    graph[0][0].kt_vec = torch.zeros(4, device=device)

    pbar = tqdm(total=len(seq), desc="Calculating repetitions", disable=not print_progress)
    for rep_index, (dists, rep) in enumerate(zip(graph[1:], seq)):
        if print_progress:
            pbar.update(1)
        T1, T2, T2dash, D, B0 = class_params(rep_index)

        angle = torch.as_tensor(rep.pulse.angle)
        phase = torch.as_tensor(rep.pulse.phase)
        shim_array = torch.as_tensor(rep.pulse.shim_array)
        if shim_array.shape[0] == 1:
            B1 = B1_all.sum(0)
        else:
            assert shim_array.shape[0] == B1_all.shape[0]
            shim = shim_array[:, 0] * torch.exp(-1j * shim_array[:, 1])
            B1 = (B1_all * shim[:, None]).sum(0)
        angle = angle * B1.abs()
        phase = phase + B1.angle()

        z_to_z = torch.cos(angle)
        p_to_p = torch.cos(angle/2)**2
        z_to_p = -0.70710678118j * torch.sin(angle) * torch.exp(1j*phase)
        p_to_z = -z_to_p.conj()
        m_to_z = -z_to_p
        m_to_p = (1 - p_to_p) * torch.exp(2j*phase)

        def calc_mag(ancestor: tuple) -> torch.Tensor:
            if ancestor[0] == 'zz':
                return ancestor[1].mag * z_to_z
            elif ancestor[0] == '++':
                return ancestor[1].mag * p_to_p
            elif ancestor[0] == 'z+':
                return ancestor[1].mag * z_to_p
            elif ancestor[0] == '+z':
                return ancestor[1].mag * p_to_z
            elif ancestor[0] == '-z':
                return ancestor[1].mag.conj() * m_to_z
            elif ancestor[0] == '-+':
                return ancestor[1].mag.conj() * m_to_p
            else:
                raise ValueError(f"Unknown transform {ancestor[0]}")

        adc = rep.adc_usage > 0
        adc_count = int(adc.sum())

        trajectory = torch.cumsum(torch.cat([
            rep.gradm * grad_scale[None, :], rep.event_time[:, None]
        ], 1), 0)
        dt = rep.event_time
        total_time = rep.event_time.sum()
        r1 = torch.exp(-total_time / torch.abs(T1))
        r2 = torch.exp(-total_time / torch.abs(T2))
        adc_rot = torch.exp(1j * rep.adc_phase).unsqueeze(1)

        # Measured states of this repetition: k-space positions and the
        # per-class amplitudes, the spatial sum is done once at the end
        meas_k = []
        meas_amp = []
        for dist in dists:
            ancestors = list(filter(
                lambda edge: edge[1].mag is not None, dist.ancestors
            ))
            if dist.dist_type != 'z0' and dist.latent_signal < min_latent_signal:
                continue
            if dist.dist_type != 'z0' and len(ancestors) == 0:
                continue

            dist.mag = sum([calc_mag(ancestor) for ancestor in ancestors])

            if dist.dist_type == 'z0':
                dist.kt_vec = torch.zeros(4, device=device)
            elif ancestors[0][0] in ['-+', '-z']:
                dist.kt_vec = -1.0 * ancestors[0][1].kt_vec
            else:
                dist.kt_vec = ancestors[0][1].kt_vec.clone()

            dist_traj = dist.kt_vec + trajectory

            k2 = dist_traj[:, :3]
            k1 = torch.empty_like(k2)
            k1[0, :] = dist.kt_vec[:3]
            k1[1:, :] = k2[:-1, :]
            b = 1/3 * (2 * torch.pi)**2 * dt * (k1**2 + k1*k2 + k2**2).sum(1)
            diffusion = torch.exp(-1e-9 * D * torch.cumsum(b, 0)[:, None])

            if dist.dist_type == '+' and dist.emitted_signal >= min_emitted_signal:
                adc_dist_traj = dist_traj[adc, :]
                T2_decay = torch.exp(-trajectory[adc, 3:] / torch.abs(T2))
                T2dash_decay = torch.exp(-torch.abs(adc_dist_traj[:, 3:]) / torch.abs(T2dash))
                b0_rot = torch.exp(-2j * np.pi * (adc_dist_traj[:, 3:] * B0))
                dephasing = data.dephasing_func(
                    adc_dist_traj[:, :3], data.nyquist)[:, None]
                # shape: events x classes
                meas_amp.append(
                    1.41421356237 * dist.mag.unsqueeze(0)
                    * b0_rot * T2_decay * T2dash_decay * diffusion[adc, :] * dephasing
                )
                meas_k.append(adc_dist_traj[:, :3])

            if dist.dist_type == '+':
                dist.mag = dist.mag * r2 * diffusion[-1, :]
                dist.kt_vec = dist_traj[-1]
            else:
                k = 2 * torch.pi * torch.linalg.vector_norm(dist.kt_vec[:3])
                diffusion = torch.exp(-1e-9 * D * total_time * k**2)
                dist.mag = dist.mag * r1 * diffusion
            if dist.dist_type == 'z0':
                dist.mag = dist.mag + 1 - r1

        if meas_k and adc_count > 0:
            k_all = torch.cat(meas_k)  # (states * events) x 3
            amp = torch.cat(meas_amp).to(torch.complex64)  # (states * events) x classes
            S = class_sum(k_all)  # classes x coils x (states * events)
            rep_sig = torch.einsum("pc, cqp -> pq", amp, S)
            rep_sig = rep_sig.view(len(meas_k), adc_count, coil_count).sum(0)
        else:
            rep_sig = torch.zeros(adc_count, coil_count, dtype=torch.cfloat, device=device)

        signal.append(rep_sig * adc_rot[adc])

        if clear_state_mag:
            for dist in dists:
                for ancestor in dist.ancestors:
                    ancestor[1].mag = None

    if print_progress:
        pbar.close()
        print('Done.')

    return torch.cat(signal)
