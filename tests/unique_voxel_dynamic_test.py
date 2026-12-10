"""Check execute_graph_unique_voxel against execute_graph, static and dynamic.

A 16x16x1 phantom with three tissues (plus background) whose T1 changes a lot
during a ~3 s inversion-recovery FLASH; T2 also changes in one tissue. The
unique-voxel signal must match the reference execute_graph signal to the NUFFT
accuracy (~1e-5 relative), for the DynamicSimData and for a static phantom.

Run: python tests/unique_voxel_dynamic_test.py
"""
import os
import tempfile

import numpy as np
import torch
import MRzeroCore as mr0

N = 16


def make_seq(shots=4, lines_per_shot=16, TR=5e-3, TI=0.1, RR=0.8):
    """IR + segmented FLASH, one shot per RR interval, Cartesian lines."""
    seq = mr0.Sequence()
    lines = np.arange(N) - N // 2
    for s in range(shots):
        rep = seq.new_rep(2)
        rep.pulse.usage = mr0.PulseUsage.STORE
        rep.pulse.angle = np.pi
        rep.event_time[:] = TI / 2
        rep.gradm[1, :] = 0
        for i in range(lines_per_shot):
            y = lines[(s * lines_per_shot + i) % N]
            rep = seq.new_rep(2 + N + 1)
            rep.pulse.usage = mr0.PulseUsage.EXCIT
            rep.pulse.angle = np.deg2rad(15)
            rep.pulse.phase = 0.5 * np.deg2rad(117) * (i**2 + i + 2)
            rep.event_time[:] = TR / (N + 3)
            rep.gradm[0, :] = torch.tensor([-N / 2, float(y), 0.0])
            rep.gradm[1:N + 1, 0] = 1
            rep.adc_usage[1:N + 1] = 1
            rep.adc_phase[1:N + 1] = np.pi / 2 - rep.pulse.phase
            rep.gradm[N + 1, :] = torch.tensor([-N / 2, -float(y), 0.0])
            rep.gradm[N + 2, 0] = 0
        # recovery to the next heartbeat
        rep = seq.new_rep(1)
        rep.pulse.angle = 0
        rep.event_time[:] = RR - TI - lines_per_shot * TR
    return seq


def make_phantom_file(path):
    seg = np.zeros((N, N, 1), dtype=int)
    seg[2:8, 2:14] = 1
    seg[8:14, 2:8] = 2
    seg[8:14, 8:14] = 3
    times = np.array([0.0, 1.0, 2.0, 3.0])
    T1_course = {1: [1.0, 0.4, 0.5, 0.6], 2: [0.8, 0.3, 0.35, 0.45], 3: [1.2, 1.2, 1.2, 1.2]}
    T2_course = {1: [0.05, 0.05, 0.05, 0.05], 2: [0.1, 0.06, 0.07, 0.08], 3: [0.04] * 4}
    T1 = np.zeros((len(times), N, N, 1)); T2 = np.zeros_like(T1)
    PD = np.zeros((N, N, 1))
    for t, pd in zip((1, 2, 3), (0.8, 0.95, 0.7)):
        m = seg == t
        PD[m] = pd
        for f in range(len(times)):
            T1[f][m] = T1_course[t][f]
            T2[f][m] = T2_course[t][f]
    np.savez(path, PD_map=PD, T1_map=T1, T2_map=T2, T2dash_map=np.full_like(PD, 0.03),
             D_map=np.zeros_like(PD), B0_map=np.zeros_like(PD), B1_map=np.ones_like(PD),
             FOV=np.array([0.2, 0.2, 0.01]), time_points=times)


def rel_err(a, b):
    return float((a - b).abs().max() / b.abs().max())


def main():
    torch.manual_seed(0)
    seq = make_seq()
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "dyn.npz")
        make_phantom_file(path)
        phantom = mr0.DynamicVoxelPhantom.load(path)

    total = float(phantom.repetition_times(seq)[-1])
    print(f"{len(seq)} repetitions, sequence {total:.2f} s, frames at {phantom.time_points.tolist()} s")

    results = {}
    for label, start in (("dynamic", 0.0), ("dynamic, start 0.5 s", 0.5)):
        data = phantom.build(seq, start_time=start)
        graph = mr0.compute_graph(seq, data, 200, 1e-4)
        ref = mr0.execute_graph(graph, seq, data, 1e-4, 1e-4, print_progress=False)
        graph = mr0.compute_graph(seq, data, 200, 1e-4)
        uv = mr0.execute_graph_unique_voxel(graph, seq, data, 1e-4, 1e-4, print_progress=False)
        results[label] = rel_err(uv, ref)

    # Static: first frame only, VoxelGridPhantom path must be unchanged
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "static.npz")
        make_phantom_file(path)
        d = dict(np.load(path))
        d["T1_map"] = d["T1_map"][0]; d["T2_map"] = d["T2_map"][0]; d.pop("time_points")
        np.savez(path, **d)
        static = mr0.VoxelGridPhantom.load(path)
    data = static.build()
    graph = mr0.compute_graph(seq, data, 200, 1e-4)
    ref = mr0.execute_graph(graph, seq, data, 1e-4, 1e-4, print_progress=False)
    graph = mr0.compute_graph(seq, data, 200, 1e-4)
    uv = mr0.execute_graph_unique_voxel(graph, seq, data, 1e-4, 1e-4, print_progress=False)
    results["static"] = rel_err(uv, ref)

    # The dynamic signal must really differ from the static one (T1 changes)
    data = phantom.build(seq)
    graph = mr0.compute_graph(seq, data, 200, 1e-4)
    dyn = mr0.execute_graph(graph, seq, data, 1e-4, 1e-4, print_progress=False)
    results["dynamic vs static (should be large)"] = rel_err(dyn, ref)

    for k, v in results.items():
        print(f"  {k:38s} max rel. error {v:.2e}")
    assert results["static"] < 1e-4
    assert results["dynamic"] < 1e-4
    assert results["dynamic, start 0.5 s"] < 1e-4
    assert results["dynamic vs static (should be large)"] > 1e-2
    print("OK")


if __name__ == "__main__":
    main()
