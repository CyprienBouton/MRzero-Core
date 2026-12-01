"""Phantoms whose tissue parameters change during the acquisition.

A :class:`DynamicVoxelPhantom` is a :class:`VoxelGridPhantom` where T1, T2,
T2', D and B0 are given as a series of 3D snapshots ("frames") at the times
``time_points``. A typical application is a contrast agent (Gd) injection,
where T1 and T2 drop while a sequence is running.

Building the phantom for a sequence (:meth:`DynamicVoxelPhantom.build`) returns
a :class:`DynamicSimData`. It stores the frames (only voxels above the PD
threshold) plus, for every repetition of the sequence, which two frames to
interpolate linearly and with which weight. During simulation, the
parameters of a repetition are obtained with :meth:`DynamicSimData.get_params`,
so only one interpolated set of maps exists in memory at a time.

Within a repetition the parameters are constant, they are sampled at the
start of the repetition. Outside of the ``time_points`` range, the first or
last frame is used (no extrapolation).
"""
from __future__ import annotations
from typing import Callable, Any, Literal, Optional, Dict
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.animation import PillowWriter
from mpl_toolkits.axes_grid1 import make_axes_locatable
from .sim_data import SimData
from ..sequence import Sequence
from ..util import imshow, imshow_image
from .voxel_grid_phantom import (
    VoxelGridPhantom,
    generate_B0_B1,
    center_affine,
    rescale_affine,
    dephasing_func_for,
    grid_voxel_pos,
)


#: Tissue parameters that can change over time (one 3D map per frame)
DYNAMIC_MAPS = ("T1", "T2", "T2dash", "D", "B0")


def interpolation_weights(time_points: torch.Tensor, times: torch.Tensor
                          ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Linear interpolation of frames given at ``time_points`` to ``times``.

    Returns ``(left, right, alpha)``, each with one entry per element of
    ``times``, so that ``value(t) = lerp(frame[left], frame[right], alpha)``.
    Times before the first / after the last time point use the first / last
    frame (no extrapolation).

    Parameters
    ----------
    time_points : torch.Tensor
        Strictly increasing times of the frames [s].
    times : torch.Tensor
        Times at which the frames are sampled [s].

    Returns
    -------
    (torch.Tensor, torch.Tensor, torch.Tensor)
        Left and right frame indices (int64) and interpolation weight
        (float32, in [0, 1]), all on the CPU.
    """
    # float64: avoid precision issues for long acquisitions
    tp = torch.as_tensor(time_points).detach().cpu().double().reshape(-1)
    t = torch.as_tensor(times).detach().cpu().double().reshape(-1)
    frame_count = tp.numel()

    if frame_count == 1:
        zeros = torch.zeros(t.numel(), dtype=torch.long)
        return zeros, zeros.clone(), torch.zeros(t.numel(), dtype=torch.float32)

    # tp[right - 1] < t <= tp[right], clamped to valid frame pairs
    right = torch.searchsorted(tp, t).clamp(1, frame_count - 1)
    left = right - 1
    # Clamping alpha to [0, 1] holds the first / last frame outside the range
    alpha = ((t - tp[left]) / (tp[right] - tp[left])).clamp(0.0, 1.0)
    return left, right, alpha.float()


class DynamicSimData(SimData):
    """:class:`SimData` with tissue parameters that change over time.

    Not intended to be created directly, use :meth:`DynamicVoxelPhantom.build`.
    All attributes of :class:`SimData` are available, except that the maps
    ``T1``, ``T2``, ``T2dash``, ``D`` and ``B0`` have the shape
    ``(frame_count, voxel_count)``. Use :meth:`get_params` to get the maps of
    a repetition.

    Additional attributes
    ---------------------
    interp_left : torch.Tensor
        (repetition_count, ) left frame index of every repetition.
    interp_right : torch.Tensor
        (repetition_count, ) right frame index of every repetition.
    interp_alpha : torch.Tensor
        (repetition_count, ) interpolation weight between the left and right
        frame (0 = left, 1 = right).

    The interpolation tensors are small and always kept on the CPU, also
    after :meth:`cuda`; only the maps are moved.
    """

    is_dynamic = True

    def __init__(
        self,
        PD: torch.Tensor,
        T1: torch.Tensor,
        T2: torch.Tensor,
        T2dash: torch.Tensor,
        D: torch.Tensor,
        B0: torch.Tensor,
        B1: torch.Tensor,
        coil_sens: torch.Tensor,
        size: torch.Tensor,
        affine: torch.Tensor,
        voxel_pos: torch.Tensor,
        nyquist: torch.Tensor,
        dephasing_func: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        recover_func: Callable[[DynamicSimData], Any] | None = None,
        phantom_motion=None,
        voxel_motion=None,
        tissue_masks: Optional[Dict[str, torch.Tensor]] = None,
        *,
        interp_left: torch.Tensor,
        interp_right: torch.Tensor,
        interp_alpha: torch.Tensor,
    ) -> None:
        """Create a :class:`DynamicSimData` instance from the given tensors.

        Same arguments as :class:`SimData`, but ``T1``, ``T2``, ``T2dash``,
        ``D`` and ``B0`` have the shape ``(frame_count, voxel_count)``.
        The keyword-only ``interp_*`` tensors (see class docs, e.g. from
        :func:`interpolation_weights`) define the parameters of every
        repetition of the simulated sequence.
        """
        super().__init__(
            PD, T1, T2, T2dash, D, B0, B1, coil_sens, size, affine,
            voxel_pos, nyquist, dephasing_func, recover_func,
            phantom_motion, voxel_motion, tissue_masks,
        )
        left = torch.as_tensor(interp_left).detach().cpu().long().reshape(-1)
        right = torch.as_tensor(interp_right).detach().cpu().long().reshape(-1)
        alpha = torch.as_tensor(interp_alpha).detach().cpu().float().reshape(-1)
        if not (left.shape == right.shape == alpha.shape):
            raise Exception("interp_left, interp_right and interp_alpha must have the same length")
        frame_count = self.T1.shape[0]
        if left.numel() > 0 and (
            min(int(left.min()), int(right.min())) < 0
            or max(int(left.max()), int(right.max())) >= frame_count
        ):
            raise Exception(f"Interpolation indices must be in [0, {frame_count})")
        self.interp_left = left.clone()
        self.interp_right = right.clone()
        self.interp_alpha = alpha.clone()

    @staticmethod
    def _check_voxel_shapes(PD, T1, T2, T2dash, D, B0) -> None:
        """Maps must be ``(frame_count, voxel_count)``, PD ``(voxel_count, )``."""
        if not PD.ndim == 1:
            raise Exception("Data must be 1D (flattened)")
        maps = (T1, T2, T2dash, D, B0)
        if any(m.ndim != 2 for m in maps):
            raise Exception("Dynamic maps must have shape [frame_count, voxel_count]")
        if not (T1.shape == T2.shape == T2dash.shape == D.shape == B0.shape
                and T1.shape[1] == PD.shape[0]):
            raise Exception("Mismatch of voxel-data shapes")

    @property
    def frame_count(self) -> int:
        """Number of stored frames (snapshots of the dynamic maps)."""
        return self.T1.shape[0]

    @property
    def rep_count(self) -> int:
        """Number of repetitions this data was built for."""
        return self.interp_left.numel()

    def check_rep_count(self, rep_count: int) -> None:
        """Raise if this data was built for a different number of repetitions."""
        if rep_count != self.rep_count:
            raise ValueError(
                f"This DynamicSimData was built for {self.rep_count} repetitions, "
                f"but the simulated sequence has {rep_count}. Build the phantom "
                f"for the simulated sequence, e.g. phantom.build(seq)."
            )

    def get_params(self, rep_index: int) -> dict[str, torch.Tensor]:
        """Return the T1, T2, T2', D and B0 maps of the given repetition.

        The maps are linearly interpolated between the two frames closest to
        the time of the repetition. Differentiable w.r.t. the stored maps.
        """
        left = int(self.interp_left[rep_index])
        right = int(self.interp_right[rep_index])
        alpha = float(self.interp_alpha[rep_index])

        def interp(frames: torch.Tensor) -> torch.Tensor:
            if left == right or alpha == 0.0:
                return frames[left]
            if alpha == 1.0:
                return frames[right]
            return torch.lerp(frames[left], frames[right], alpha)

        return {key: interp(getattr(self, key)) for key in DYNAMIC_MAPS}

    def mean_params(self, rep_count: int) -> dict[str, list[float]]:
        """Mean T1, T2, T2' and D (over all voxels) for every repetition.

        Used by :func:`compute_graph` so that the prepass follows the
        changing relaxation. Because the mean is linear, it is identical to
        the mean of the maps returned by :meth:`get_params`.
        """
        self.check_rep_count(rep_count)
        left = self.interp_left
        right = self.interp_right
        alpha = self.interp_alpha.double()

        params = {}
        for key in ("T1", "T2", "T2dash", "D"):
            frame_mean = getattr(self, key).detach().double().mean(1).cpu()
            params[key] = torch.lerp(frame_mean[left], frame_mean[right], alpha).tolist()
        return params

    def _moved(self, move: Callable[[torch.Tensor], torch.Tensor]) -> DynamicSimData:
        return DynamicSimData(
            move(self.PD),
            move(self.T1),
            move(self.T2),
            move(self.T2dash),
            move(self.D),
            move(self.B0),
            move(self.B1),
            move(self.coil_sens),
            move(self.size),
            move(self.affine),
            move(self.voxel_pos),
            move(self.nyquist),
            self.dephasing_func,
            self.recover_func,
            self.phantom_motion,
            self.voxel_motion,
            tissue_masks={k: move(v) for k, v in self.tissue_masks.items()},
            interp_left=self.interp_left,
            interp_right=self.interp_right,
            interp_alpha=self.interp_alpha,
        )

    def cuda(self) -> DynamicSimData:
        """Move the simulation data to the default CUDA device."""
        return self._moved(lambda t: t.cuda())

    def cpu(self) -> DynamicSimData:
        """Move the simulation data to the CPU."""
        return self._moved(lambda t: t.cpu())


class DynamicVoxelPhantom(VoxelGridPhantom):
    """:class:`VoxelGridPhantom` with tissue parameters that change over time.

    T1, T2, T2', D and B0 are stored as a series of 3D frames, sampled at the
    times ``time_points`` (seconds, e.g. after the start of a contrast agent
    injection). PD, B1 and coil sensitivities are static. Geometry (affine,
    size, voxel positions) works exactly as for :class:`VoxelGridPhantom`.

    Attributes
    ----------
    PD : torch.Tensor
        (sx, sy, sz) tensor containing the Proton Density [a.u.].
    T1 : torch.Tensor
        (frame_count, sx, sy, sz) T1 relaxation per frame [s].
    T2 : torch.Tensor
        (frame_count, sx, sy, sz) T2 relaxation per frame [s].
    T2dash : torch.Tensor
        (frame_count, sx, sy, sz) T2' dephasing per frame [s].
    D : torch.Tensor
        (frame_count, sx, sy, sz) diffusion coefficient per frame [10^-3 mm²/s].
    B0 : torch.Tensor
        (frame_count, sx, sy, sz) B0 inhomogeneities per frame [Hz].
    B1 : torch.Tensor
        (coil_count, sx, sy, sz) tensor of RF coil profiles.
    coil_sens : torch.Tensor
        (coil_count, sx, sy, sz) tensor of coil sensitivities.
    affine : torch.Tensor
        Affine matrix of the phantom data, in millimeters (see
        :class:`VoxelGridPhantom`). ``size`` is derived from it.
    tissue_masks : Dict[str, torch.Tensor]
        Segmentation masks for different tissues. The keys are the tissue names.
    time_points : torch.Tensor
        (frame_count, ) strictly increasing time of every frame [s].
    """

    def __init__(
        self,
        PD: torch.Tensor,
        T1: torch.Tensor,
        T2: torch.Tensor,
        T2dash: torch.Tensor,
        D: torch.Tensor,
        B0: torch.Tensor,
        B1: torch.Tensor,
        coil_sens: torch.Tensor,
        affine: torch.Tensor,
        phantom_motion=None,
        voxel_motion=None,
        tissue_masks: Optional[Dict[str, torch.Tensor]] = None,
        time_points: Optional[torch.Tensor] = None,
    ) -> None:
        """Set the phantom attributes to the provided parameters.

        Each of ``T1``, ``T2``, ``T2dash``, ``D`` and ``B0`` is either a
        ``(frame_count, sx, sy, sz)`` tensor or a static ``(sx, sy, sz)`` map.
        Static maps are broadcast to all frames with ``expand`` (no copy:
        :meth:`torch.Tensor.clone` them before modifying single frames in
        place).

        ``time_points`` is required if any map has more than one frame. If
        it is omitted and all maps are static, the phantom has a single frame
        at t = 0 and behaves like a :class:`VoxelGridPhantom`.
        """
        super().__init__(
            PD, T1, T2, T2dash, D, B0, B1, coil_sens, affine,
            phantom_motion, voxel_motion, tissue_masks,
        )

        if time_points is None:
            frame_counts = {
                getattr(self, key).shape[0] for key in DYNAMIC_MAPS
                if getattr(self, key).ndim == 4
            }
            if frame_counts - {1}:
                raise ValueError(
                    "time_points is required for maps with more than one frame"
                )
            time_points = torch.zeros(1)

        self.time_points = torch.as_tensor(time_points, dtype=torch.float32).reshape(-1)
        frame_count = self.time_points.numel()
        if frame_count == 0:
            raise ValueError("time_points must contain at least one time")
        if frame_count > 1 and not bool((self.time_points[1:] > self.time_points[:-1]).all()):
            raise ValueError("time_points must be strictly increasing")

        for key in DYNAMIC_MAPS:
            value = getattr(self, key)
            if value.ndim == 3:
                value = value.expand(frame_count, *value.shape)
            if value.ndim != 4 or value.shape[0] != frame_count:
                raise ValueError(
                    f"{key} must have the shape (sx, sy, sz) or "
                    f"({frame_count}, sx, sy, sz), got {tuple(value.shape)}"
                )
            if value.shape[1:] != self.PD.shape:
                raise ValueError(
                    f"{key} has the grid {tuple(value.shape[1:])}, but PD has "
                    f"{tuple(self.PD.shape)}"
                )
            setattr(self, key, value)

    @property
    def frame_count(self) -> int:
        """Number of frames (snapshots of the dynamic maps)."""
        return self.time_points.numel()

    @staticmethod
    def repetition_times(seq: Sequence) -> torch.Tensor:
        """Start time [s] of every repetition of ``seq``, relative to its start."""
        durations = torch.tensor(
            [float(rep.event_time.sum()) for rep in seq], dtype=torch.float64
        )
        return torch.cumsum(durations, 0) - durations

    def build(self, repetition_times: Sequence | torch.Tensor,
              start_time: float = 0.0,
              PD_threshold: float = 1e-6,
              voxel_shape: Literal["sinc", "box", "point"] = "sinc"
              ) -> DynamicSimData:
        """Build a :class:`DynamicSimData` instance for simulating a sequence.

        Arguments
        ---------
        repetition_times : Sequence | torch.Tensor
            Either the simulated :class:`Sequence` (the parameters of each
            repetition are sampled at its start, see :meth:`repetition_times`),
            or a 1D tensor / list with one time [s] per repetition of the
            simulated sequence.
        start_time : float
            Time [s] of the beginning of the sequence on the time axis of
            ``time_points``, e.g. the delay between injection and scan start.
        PD_threshold : float
            All voxels with a proton density below this value are ignored.
        voxel_shape : str
            Shape of the voxels used for simulation, see :class:`VoxelGridPhantom`.
        """
        if isinstance(repetition_times, Sequence):
            times = self.repetition_times(repetition_times)
        else:
            times = torch.as_tensor(repetition_times, dtype=torch.float64).reshape(-1)
        times = times + start_time
        left, right, alpha = interpolation_weights(self.time_points, times)

        mask = self.PD > PD_threshold
        voxel_pos = grid_voxel_pos(self.affine, mask)
        dephasing_func = dephasing_func_for(voxel_shape)

        # Same behaviour as VoxelGridPhantom.build()
        if not self.tissue_masks:
            self.tissue_masks = {"combined": mask}

        time_points = self.time_points.clone()

        return DynamicSimData(
            self.PD[mask],
            # Frames, not repetitions: interpolated per repetition in get_params
            self.T1[:, mask],
            self.T2[:, mask],
            self.T2dash[:, mask],
            self.D[:, mask],
            self.B0[:, mask],
            self.B1[:, mask],
            self.coil_sens[:, mask],
            self.size,
            self.affine,
            voxel_pos,
            500 / torch.linalg.norm(self.affine[:3, :3], dim=0),
            dephasing_func,
            recover_func=lambda data: recover(mask, time_points, data),
            phantom_motion=self.phantom_motion,
            voxel_motion=self.voxel_motion,
            tissue_masks=self.tissue_masks,
            interp_left=left,
            interp_right=right,
            interp_alpha=alpha,
        )

    @classmethod
    def load(cls, file_name: str) -> DynamicVoxelPhantom:
        """Load a phantom from a .npz file, e.g. written by :meth:`save`.

        Keys: ``PD_map``, ``T1_map``, ``T2_map`` (required), ``T2dash_map``
        (default 30 ms), ``D_map`` (default 0), ``B0_map`` + ``B1_map``
        (generated if missing), ``coil_sens`` (default 1), ``affine`` (in mm)
        or ``FOV`` (in m, default 0.192 m, centered affine), ``time_points``
        (default: one frame per second) and ``tissue_*`` masks.
        Dynamic maps have the shape (frame_count, sx, sy, sz), static maps
        (sx, sy, sz) are used for all frames.
        """
        with np.load(file_name) as data:
            T1 = torch.tensor(data['T1_map'])
            T2 = torch.tensor(data['T2_map'])
            PD = torch.tensor(data['PD_map'])
            try:
                T2dash = torch.tensor(data['T2dash_map'])
            except KeyError:
                T2dash = torch.full_like(PD, 3e-2)
            try:
                D = torch.tensor(data['D_map'])
            except KeyError:
                D = torch.zeros_like(PD)
            try:
                B0 = torch.tensor(data['B0_map'])
                B1 = torch.tensor(data['B1_map'])
            except KeyError:
                B0, B1 = generate_B0_B1(PD)
            try:
                coil_sens = torch.tensor(data['coil_sens'])
            except KeyError:
                coil_sens = torch.ones(1, *PD.shape)
            try:
                time_points = torch.tensor(data['time_points'])
            except KeyError:
                time_points = None

            if 'affine' in data:
                affine = torch.tensor(data['affine'], dtype=torch.float32)
            else:
                try:
                    size = torch.tensor(data['FOV'], dtype=torch.float)
                except KeyError:
                    size = torch.tensor([0.192, 0.192, 0.192])
                affine = torch.eye(3, 4)
                affine[0, 0] = size[0] / PD.shape[0] * 1000
                affine[1, 1] = size[1] / PD.shape[1] * 1000
                affine[2, 2] = size[2] / PD.shape[2] * 1000
                affine = center_affine(affine, PD.shape)

            tissue_masks = {
                key: torch.tensor(mask)
                for key, mask in data.items()
                if key.startswith("tissue_")
            }

        if time_points is None:
            frame_count = max(
                [m.shape[0] for m in (T1, T2, T2dash, D, B0) if m.ndim == 4],
                default=1
            )
            # One frame per second, previous default of the dynamic phantom
            time_points = torch.arange(frame_count, dtype=torch.float32)
        if B1.ndim == 3:
            # Add coil-dimension
            B1 = B1[None, ...]
        if coil_sens.ndim == 3:
            coil_sens = coil_sens[None, ...]

        return cls(
            PD, T1, T2, T2dash, D, B0, B1,
            coil_sens, affine,
            tissue_masks=tissue_masks,
            time_points=time_points,
        )

    def save(self, file_name: str) -> None:
        """Save the phantom to a .npz file that can be read by :meth:`load`.

        Stores the affine (mm) and, for compatibility, the FOV (m).

        Parameters
        ----------
        file_name : str
            The name of the file to save the phantom to (``.npz`` is appended
            if missing).
        """
        if not file_name.endswith(".npz"):
            file_name += ".npz"
        np.savez(
            file_name,
            PD_map=self.PD.cpu().numpy(),
            T1_map=self.T1.cpu().numpy(),
            T2_map=self.T2.cpu().numpy(),
            T2dash_map=self.T2dash.cpu().numpy(),
            D_map=self.D.cpu().numpy(),
            B0_map=self.B0.cpu().numpy(),
            B1_map=self.B1.cpu().numpy(),
            coil_sens=self.coil_sens.cpu().numpy(),
            affine=self.affine.cpu().numpy(),
            FOV=self.size.cpu().numpy(),
            time_points=self.time_points.cpu().numpy(),
            **{f"tissue_{key}": mask.cpu().numpy() for key, mask in self.tissue_masks.items()}
        )

    def _with(self, transform_map, transform_coil, transform_mask, affine
              ) -> DynamicVoxelPhantom:
        """Copy of this phantom with every tensor transformed.

        ``transform_map`` gets (channels, sx, sy, sz) tensors (PD has a single
        channel), ``transform_coil`` the B1 and coil_sens tensors. Dynamic maps
        that are expanded static maps are transformed only once.
        """
        def dynamic(frames: torch.Tensor) -> torch.Tensor:
            if frames.shape[0] > 1 and frames.stride(0) == 0:
                # Expanded static map: transform one frame, expand again
                single = transform_map(frames[:1])
                return single.expand(frames.shape[0], *single.shape[1:])
            return transform_map(frames)

        return DynamicVoxelPhantom(
            transform_map(self.PD[None])[0],
            *[dynamic(getattr(self, key)) for key in DYNAMIC_MAPS],
            transform_coil(self.B1),
            transform_coil(self.coil_sens),
            affine,
            tissue_masks={
                key: transform_mask(mask) for key, mask in self.tissue_masks.items()
            },
            time_points=self.time_points.clone(),
        )

    def slices(self, slices: list[int]) -> DynamicVoxelPhantom:
        """Copy that only contains the selected slice(s), for all frames.

        See :meth:`VoxelGridPhantom.slices`, the affine is updated the same way.
        """
        assert all(0 <= s < self.PD.shape[2] for s in slices)

        def select(tensor: torch.Tensor) -> torch.Tensor:
            return tensor[..., slices]

        new_affine = self.affine.clone()
        new_affine[:3, 3] = self.affine[:3, 3] + self.affine[:3, 2] * slices[0]

        return self._with(select, select, select, new_affine)

    def interpolate(self, x: int, y: int, z: int) -> DynamicVoxelPhantom:
        """Return a resized copy of this phantom (all frames).

        Uses trilinear ``torch.nn.functional.interpolate`` like
        :meth:`VoxelGridPhantom.interpolate`, masks use 'area' mode. The
        affine is rescaled so that the field of view stays the same.
        """
        size = (x, y, z)

        def resample(tensor: torch.Tensor) -> torch.Tensor:
            return _resample(tensor, size)

        def resample_multicoil(tensor: torch.Tensor) -> torch.Tensor:
            re = resample(torch.real(tensor))
            im = resample(torch.imag(tensor))
            return torch.complex(re, im)

        def resample_mask(mask: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.interpolate(
                mask[None, None, ...].float(), size=size, mode='area'
            )[0, 0, ...]

        return self._with(
            resample, resample_multicoil, resample_mask,
            rescale_affine(self.affine, self.PD.shape, size),
        )

    def scale_fft(self, x: int, y: int, z: int) -> DynamicVoxelPhantom:
        """Not supported for dynamic phantoms, use :meth:`interpolate`."""
        raise NotImplementedError("DynamicVoxelPhantom does not support scale_fft, use interpolate")

    def _plot_maps(self, frame: int, plot_masks: bool, plot_slice,
                   time_unit: str, display_units: bool, title=None,
                   animated: bool = False):
        """Draw all maps of one frame; shared by :meth:`plot` and :meth:`plot_dynamic`.

        Returns the figure, the images of the dynamic maps (by name), the
        selected slice and the display scale factor of every dynamic map.
        """
        assert time_unit in ["ms", "s"], "time_unit should be either 's' or 'ms'"
        time_factor = 1e3 if time_unit == "ms" else 1
        if not 0 <= frame < self.frame_count:
            raise IndexError(f"frame {frame} out of range [0, {self.frame_count})")

        # Center slice
        if plot_slice == "center":
            s = self.PD.shape[2] // 2
        elif plot_slice == "all":
            s = slice(None)
        elif isinstance(plot_slice, int):
            s = plot_slice
        else:
            raise ValueError("expected plot_slice to be 'all', 'center' or an integer")

        print("DynamicVoxelPhantom")
        print(f"size = {self.size}")
        # Warn if we only print a part of all data
        if self.coil_sens.shape[0] > 1:
            print(f"Plotting 1st of {self.coil_sens.shape[0]} coil sens maps")
        if self.B1.shape[0] > 1:
            print(f"Plotting 1st of {self.B1.shape[0]} B1 maps")
        if self.PD.shape[2] > 1:
            print(f"Plotting slice {s} / {self.PD.shape[2]}")
        if self.frame_count > 1 and not animated:
            print(f"Plotting frame {frame} / {self.frame_count} "
                  f"(t = {float(self.time_points[frame]):.2f} s)")

        def label(name: str, unit: str) -> str:
            return f"{name} ({unit})" if display_units else name

        scale = {"T1": time_factor, "T2": time_factor, "T2dash": time_factor,
                 "D": 1, "B0": 1}
        # (subplot, title, data, dynamic map name or None, vmin)
        panels = [
            (1, label("PD", "a.u."), self.PD[:, :, s], None, 0),
            (2, f"T1 ({time_unit})", None, "T1", 0),
            (3, f"T2 ({time_unit})", None, "T2", 0),
            (4, f"T2' ({time_unit})", None, "T2dash", 0),
            (5, label("D", "$10^{-3}$ mm$^2$/s"), None, "D", 0),
            (7, label("B0", "Hz"), None, "B0", None),
            (8, label("B1", "a.u."), torch.abs(self.B1[0, :, :, s]), None, None),
            (9, label("coil sens", "a.u."), torch.abs(self.coil_sens[0, :, :, s]), None, 0),
        ]

        num_plots = 9 + (len(self.tissue_masks) if plot_masks else 0)
        cols = 3
        rows = int(np.ceil(num_plots / cols))
        fig = plt.figure(figsize=(12, rows * 3), num=title)
        if title:
            fig.suptitle(title)

        images = {}
        for index, panel_title, data, key, vmin in panels:
            kwargs = {}
            if key is not None:
                data = getattr(self, key)[frame][:, :, s] * scale[key]
                if animated:
                    # Fixed color range over all frames
                    all_frames = getattr(self, key)[..., s] * scale[key]
                    finite = all_frames[torch.isfinite(all_frames)]
                    if finite.numel() > 0:
                        kwargs["vmax"] = float(finite.max())
                        if vmin is None:
                            kwargs["vmin"] = float(finite.min())
            if vmin is not None:
                kwargs["vmin"] = vmin
            ax = plt.subplot(rows, cols, index)
            plt.title(panel_title)
            img = imshow(data, **kwargs)
            plt.axis('off')
            cax = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.05)
            plt.colorbar(img, cax=cax)
            if key is not None:
                images[key] = img

        if plot_masks:
            for i, (key, mask) in enumerate(self.tissue_masks.items()):
                plt.subplot(rows, cols, 10 + i)
                plt.title(key)
                imshow(mask)
                plt.colorbar()
                plt.axis('off')

        return fig, images, s, scale

    def plot(self, plot_masks=False, plot_slice="center", time_unit="s",
             title=None, display_units=False, t=0) -> None:
        """Print and plot all maps of one frame of this phantom.

        Parameters
        ----------
        plot_masks : bool
            Plot tissue masks stored in this phantom (assumes they exist)
        plot_slice : str | int
            If int, the specified slice is plotted. "center" plots the center
            slice and "all" plots all slices as a grid.
        time_unit : str
            Unit used to display T1, T2 and T2'. Either "s" or "ms". Default "s".
        title : None | str
            Title of the plot if given. Default is None.
        display_units : bool
            If True, also display the units of PD, D, B0, B1 and coil sens.
        t : int
            Index of the frame to display (not a time). Default 0.
        """
        self._plot_maps(t, plot_masks, plot_slice, time_unit, display_units, title)
        plt.tight_layout()
        plt.show()

    def plot_dynamic(self, plot_masks=False, plot_slice="center", time_unit="s",
                     display_units=False, delay_frame=0.1, repeat=True,
                     save_gif=False, gif_filename='dynamic_Phantom.gif', dpi=100
                     ) -> animation.FuncAnimation:
        """Animate the dynamic maps over all frames.

        Parameters
        ----------
        plot_masks, plot_slice, time_unit, display_units
            See :meth:`plot`.
        delay_frame : float
            Delay between frames in seconds (also sets the GIF frame rate).
            Default 0.1 s.
        repeat : bool
            Whether to loop the animation once it ends. Default True.
        save_gif : bool
            If True, the animation is also saved as a GIF file. Default False.
        gif_filename : str
            Filename (with extension) of the GIF. Default "dynamic_Phantom.gif".
        dpi : int
            Dots per inch of the GIF. Higher values lead to larger files.

        Returns
        -------
        matplotlib.animation.FuncAnimation
            Keep a reference to it (e.g. in Jupyter), otherwise the animation
            is garbage collected and stops.
        """
        fig, images, s, scale = self._plot_maps(
            0, plot_masks, plot_slice, time_unit, display_units, animated=True
        )
        suptitle = fig.suptitle(_format_time(float(self.time_points[0])), fontsize=16)
        plt.tight_layout()

        def update(frame: int):
            for key, img in images.items():
                data = getattr(self, key)[frame][:, :, s] * scale[key]
                img.set_data(imshow_image(data).T)
            suptitle.set_text(_format_time(float(self.time_points[frame])))
            return [*images.values(), suptitle]

        ani = animation.FuncAnimation(
            fig, update, frames=self.frame_count, blit=False,
            interval=delay_frame * 1e3, repeat=repeat
        )

        if save_gif:
            print(f"Saving animation to {gif_filename}...")
            fps = max(1, round(1 / delay_frame))
            ani.save(gif_filename, writer=PillowWriter(fps=fps), dpi=dpi)
            print("Saved.")

        plt.show()
        return ani


def _format_time(time: float) -> str:
    """Title of an animation frame: mm:ss above one minute, else seconds."""
    if time >= 60:
        minutes, seconds = divmod(time, 60)
        return f"Time: {int(minutes):02d}:{int(seconds):02d}"
    return f"Time: {time:.1f} s"


def _resample(tensor: torch.Tensor, size: tuple[int, int, int]) -> torch.Tensor:
    """Trilinear resampling of a real (channels, sx, sy, sz) tensor.

    Like the helper in :meth:`VoxelGridPhantom.interpolate`, infinite values
    (e.g. T2 = inf for "no relaxation") are not turned into NaN but stamped
    onto every output voxel they contribute to.
    """
    src = tensor[None, ...].float()
    finite = torch.isfinite(src)
    if bool(finite.all()):
        return torch.nn.functional.interpolate(src, size=size, mode='trilinear')[0]
    filled = torch.where(finite, src, torch.zeros_like(src))
    out = torch.nn.functional.interpolate(filled, size=size, mode='trilinear')[0]
    for sign in (float("inf"), float("-inf")):
        mass = torch.nn.functional.interpolate(
            (src == sign).to(src.dtype), size=size, mode='trilinear'
        )[0]
        out = torch.where(mass > 0, torch.full_like(out, sign), out)
    return out


def recover(mask: torch.Tensor, time_points: torch.Tensor,
            sim_data: DynamicSimData) -> DynamicVoxelPhantom:
    """Provided to :class:`DynamicSimData` to reverse :meth:`DynamicVoxelPhantom.build`."""
    mask = mask.to(sim_data.device)

    def to_full(sparse: torch.Tensor) -> torch.Tensor:
        # 1D: (voxels, ), 2D: (frames or coils, voxels)
        assert sparse.ndim < 3
        if sparse.ndim == 2:
            full = torch.zeros(
                [sparse.shape[0], *mask.shape], dtype=sparse.dtype, device=mask.device)
            full[:, mask] = sparse
        else:
            full = torch.zeros(mask.shape, dtype=sparse.dtype, device=mask.device)
            full[mask] = sparse
        return full

    return DynamicVoxelPhantom(
        to_full(sim_data.PD),
        to_full(sim_data.T1),
        to_full(sim_data.T2),
        to_full(sim_data.T2dash),
        to_full(sim_data.D),
        to_full(sim_data.B0),
        to_full(sim_data.B1),
        to_full(sim_data.coil_sens),
        sim_data.affine,
        time_points=time_points,
    )
