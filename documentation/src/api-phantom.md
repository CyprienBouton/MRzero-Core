# Simulation Phantoms

Phantoms based on BrainWeb data can be downloaded and generated easily, as explained in [Generating Phantoms](nifti-generate.md).
The data required by the simulation defined by [`SimData`](#simdata).
It should not be created directly, but rather by defining or loading a [`VoxelGridPhantom`](#voxelgridphantom) or [`CustomVoxelPhantom`](#customvoxelphantom).

Example for loading a BrainWeb phantom, scaling it and using it as [`SimData`](#simdata) on the GPU:

```python
phantom = mr0.VoxelGridPhantom.load("subject05.npz")
phantom = phantom.interpolate(128, 128, 32).slices([16])
data = phantom.build().cuda()
```

> [!TIP]
> A new type of phantoms is now officially supported!
> These are based on NIfTIs and allow partial volume effects, segmented phantoms and easy phantom reconfiguration without code changes.
> Take a look at their [description](nifti.md) and [API](api-nifti.md).

## Voxel Shape

Simulation data (and therefore all Phantoms) define a shape for their voxels.
The following options are available:

| Shape          | Description |
| -------------- |-------------|
| `"exact_sinc"` | Sinc shape = rect function as k-space drop off |
| `"sinc"`       | Sigmoid (rounded rect) in k-space for differentiability |
| `"box"`        | A box shaped voxel, with a sinc shaped k-space responce |
| `"gauss"`      | Normal distribution voxel shape, available for [`CustomVoxelPhantom`](#customvoxelphantom) |

*Most cases should use `"sinc"`:*\
Input maps, signals, and reconstructed images are all sampled as *points*.
Extending this bandwidth-limited data to continuous functions means that *sinc*-shaped voxels are the correct form in basically all cases.
Using box-shaped voxels means that a round trip of putting maps into the simulation and then quantifying them from the reconstructed images will inevitably blur them.
Box shaped voxels do *not* have flat signal response like sinc shaped voxels have (up to the nyquist frequency).
Point shaped voxels would be a good fit too, except that they would prohibit gradient spoiling (and are a bad description of actual tissue).

## `SimData`

Contains the data used for simulation (together with the [`Sequence`](api-sequence.md#sequence)). The values are flattened tensors, which only contain voxels with a non-zero proton density.

```python
# Usually not constructed directly but via the `.build()` function on a phantom
SimData(PD, T1, T2, T2dash, D, B0, B1, coil_sens, voxel_pos, nyquist, dephasing_func, recover_func=None, phantom_motion=None, voxel_motion=None, tissue_masks=None)
```

| Parameter | Description |
| --------- | ----------- |
| `PD` | proton density |
| `T1` | \\(T_1\\) relaxation time (seconds) |
| `T2` | \\(T_2\\) relaxation time (seconds) |
| `T2dash` | \\(T_2'\\) dephasing time (seconds) |
| `D` | isometric diffusion coefficient (10^-3 mm^2/s) |
| `B0` | \\(B_0\\) off-resonance (Hz) |
| `B1` | per-coil \\(B_1\\) inhomogeneity (normalized) |
| `coil_sens` | per-coil sensitivity (normalized) |
| `size` | physical phantom size (meters) |
| `voxel_pos` | voxel position tensor |
| `nyquist` | Nyquist frequency, given by phantom size and resolution |
| `dephasing_func` | k-space response of voxel shape |
| `recover_func` | optional - provided by phantoms to revert `.build()` function |
| `phantom_motion` | optional rigid phantom motion trajectory |
| `voxel_motion` | optional per-voxel motion trajectory |
| `tissue_masks` | optional dictionary of masks, useful for learning tasks |

- `SimData.cpu()`: move data to the CPU
- `SimData.cuda()`: move data to the GPU
- `SimData.device` (property): the device of the repetition data
- `SimData.recover()`: reconstruct the [`VoxelGridPhantom`](#voxelgridphantom) or [`CustomVoxelPhantom`](#customvoxelphantom) that was used to build this `SimData` 
- `SimData.get_params(rep_index)`: the `T1`, `T2`, `T2dash`, `D` and `B0` maps used for a repetition; the stored maps for static data, interpolated maps for [dynamic phantoms](#dynamicvoxelphantom)


## `VoxelGridPhantom`

Phantom format where tissue parameters are cartesian grids of voxels. The data is stored in 3D or 4D tensors with indices `[(channel), x, y, z]`.

```python
VoxelGridPhantom(PD, T1, T2, T2dash, D, B0, B1, coil_sens, size, phantom_motion=None, voxel_motion=None, tissue_masks=None)
```

Parameters of this function are identical to those of [`SimData`](#simdata), except that they are stored in 3D or 4D tensors.
They are indexed `[(channel), x, y, z]`.

- `VoxelGridPhantom.load(file_name)`: Loading phantom from a .npz file
- `VoxelGridPhantom.load_mat(file_name, ...)`: Loading phantom from a .mat file
- `VoxelGridPhantom.slices(slices)`: Removing all but the specified list of slices (in z direction)
- `VoxelGridPhantom.scale_fft()`: Resizing the phantom by doing FFT -> truncate -> FFt
- `VoxelGridPhantom.interpolate()`: Resizing the phantom by using `torch.nn.functional.interpolate(..., mode='trilinear')`
- `VoxelGridPhantom.plot()`: Plotting all maps of the phantom (center slice)
- `VoxelGridPhantom.build(PD_threshold)`: Convert this phantom into [`SimData`](#simdata), sparsifying the arrays (flattening and masking where `pd < PD_threshold`)

## `DynamicVoxelPhantom`

A [`VoxelGridPhantom`](#voxelgridphantom) whose `T1`, `T2`, `T2dash`, `D` and `B0` change during the acquisition, for example while a contrast agent (Gd) is injected.
These maps are stored as frames with the shape `[frame, x, y, z]`, sampled at the times `time_points` (seconds).
`PD`, `B1`, `coil_sens` and the geometry (`affine`, `size`) are static and work exactly like in [`VoxelGridPhantom`](#voxelgridphantom).

```python
DynamicVoxelPhantom(PD, T1, T2, T2dash, D, B0, B1, coil_sens, affine, phantom_motion=None, voxel_motion=None, tissue_masks=None, time_points=None)
```

Each dynamic map is either `[frame, x, y, z]` or a static `[x, y, z]` map, which is used for all frames.
`time_points` must be strictly increasing and is required as soon as a map has more than one frame.

Building the phantom needs the timing of the simulated sequence: `build(seq)` samples the maps at the start of every repetition, linearly interpolating between the two nearest frames (before the first / after the last time point, the first / last frame is used).
Within a repetition the parameters are constant.
The returned `DynamicSimData` is used like [`SimData`](#simdata) by [`compute_graph`](api-simulation.md#compute_graph) (which runs the prepass with the mean T1, T2, T2' and D of every repetition), [`execute_graph`](api-simulation.md#execute_graph) and `isochromat_sim`.

```python
import torch
import MRzeroCore as mr0

static = mr0.VoxelGridPhantom.load_mat("numerical_brain_cropped.mat")
static = static.interpolate(64, 64, 1)

# Gd uptake: R1 = 1/T1 increases by r1 * C(t) in the whole object
time_points = torch.linspace(0, 300, 31)       # one frame every 10 s
concentration = 0.5 * (1 - torch.exp(-time_points / 60))  # mmol/l
r1 = 4.5                                       # relaxivity [1/(s mmol/l)]
R1 = 1 / static.T1[None] + r1 * concentration[:, None, None, None]

phantom = mr0.DynamicVoxelPhantom(
    static.PD, 1 / R1, static.T2, static.T2dash, static.D, static.B0,
    static.B1, static.coil_sens, static.affine, time_points=time_points,
)
phantom.plot_dynamic()  # animate the maps

# The sequence starts 30 s after the injection
data = phantom.build(seq, start_time=30.0)
graph = mr0.compute_graph(seq, data, 200, 1e-3)
signal = mr0.execute_graph(graph, seq, data)
```

- `DynamicVoxelPhantom.build(repetition_times, start_time=0, PD_threshold=1e-6, voxel_shape="sinc")`: convert into `DynamicSimData` for the given `Sequence` (or a tensor with one time per repetition); `start_time` is the start of the sequence on the `time_points` axis
- `DynamicVoxelPhantom.repetition_times(seq)`: start time of every repetition of `seq`
- `DynamicVoxelPhantom.load(file_name)` / `save(file_name)`: `.npz` with the same keys as [`VoxelGridPhantom.load`](#voxelgridphantom) plus `time_points`, `affine` and `coil_sens`
- `DynamicVoxelPhantom.slices(slices)`, `interpolate(x, y, z)`: like [`VoxelGridPhantom`](#voxelgridphantom), applied to all frames
- `DynamicVoxelPhantom.plot(..., t=0)`: plot all maps of frame `t`
- `DynamicVoxelPhantom.plot_dynamic(..., delay_frame=0.1, save_gif=False)`: animate the dynamic maps over all frames, optionally saved as GIF; returns the animation
- `DynamicSimData.get_params(rep_index)`: interpolated `T1`, `T2`, `T2dash`, `D` and `B0` of a repetition (available on every `SimData`, where it returns the static maps)

> [!NOTE]
> The data is built for one specific sequence: simulating a sequence with a different number of repetitions raises an error.
> Static maps are broadcast to all frames without copying; `clone()` them before modifying single frames in place.

## `TissueDict`

A tissue dictionary can store multiple, overlapping tissues (which lead to partial volume effects).
It is a dictionary of [`VoxelGridPhantom`s](#voxelgridphantom) and provides additional helper functions.

`TissueDict` is modelled to hold the data loaded from a [`NiftiPhantom`](api-nifti.md#niftiphantom).
To load such a file, you can call `TissueDict.load()` with the config `.json` of the NIfTI phantom.
Alternatively, you can create a [`NiftiPhantom`](api-nifti.md#niftiphantom) and then load the phantom (and the volume data) with `TissueDict.load()` - this time passing a *folder* and the [`NiftiPhantom`](api-nifti.md#niftiphantom).

```python
TissueDict(dict[str, VoxelGridPhantom])
```

- `TissueDict.load(path, config=None)`: either load from `.json` or from a dir + [`NiftiPhantom`](api-nifti.md#niftiphantom)
- `TissueDict.save(path, gyro, B0)`: save as [NIfTI phantom](nifti.md) (via `bifti.NumpyPhantom.save`; NIfTIs are named after the `.json`, nearly constant maps are stored as values)
- `TissueDict.interpolate()`: apply [`VoxelGridPhantom.interpolate()] to all tissues
- `TissueDict.slices()`: apply [`VoxelGridPhantom.slices()] to all tissues
- `TissueDict.combine()`: merge all tissues into a single [`VoxelGridPhantom`](#voxelgridphantom)
- `TissueDict.build(PD_threshold, voxel_shape)`: convert into [`SimData`](#simdata)

## `CustomVoxelPhantom`

Phantom format where tissue parameters are 1D lists of voxels with arbitrary positions.

```python
CustomVoxelPhantom(pos, PD=1.0, T1=1.5, T2=0.1, T2dash=0.05, D=1.0, B0=0.0, B1=1.0, voxel_size=0.1, voxel_shape="sinc")
```

> The `size` of this phantom is computed from the extends of the voxel positions.\
>  Useful for testing reconstruction, sub-voxel positioning, teaching and more.

Parameters of this function are identical to those of [`SimData`](#simdata), except that they can also be python lists (and are converted to tensors internally).
In addition, it contains a convenience method for plotting the phantom by rendering the voxels (and their selected shape) at any resolution.

- `CustomVoxelPhantom.generate_PD_map()`: Voxels can be sinc- box- or gauss-shaped and at arbitrary positions. This function renders them into a fixed-resolution proton density map.
- `CustomVoxelPhantom.plot()`: Render and plot all maps of this phantom
- `CustomVoxelPhantom.build()`: Convert into [`SimData`](#simdata) instance for simulation