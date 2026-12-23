"""Log-strength derivatives of the actual, cropped PreMODIT deposits."""

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exojax.database.contracts import Lines, MDBMeta, MDBSnapshot
from exojax.opacity import (
    OpaPremodit, lbd_log_strength_vjp_from_file, load_lbd, save_lbd, save_line_map, saveopa,
)

GRID = np.geomspace(1000.0, 1004.0, 64)
# Unsorted input, both endpoints, two excluded rows and a 2:1 blend.
NU = np.array([1004.0, 999.0, 1001.1, 1000.0, 1001.1, 1002.8, 1005.0])
S = 1e-22 * np.array([3., 4., 2., 1., 1., 2., 5.])


def build(strength=S, *, track=False, mode=1, kernel="real_space", multi=False, **kwargs):
    snap = MDBSnapshot(
        meta=MDBMeta("exomol", 28., np.array([296., 1500.]), np.array([1., 6.])),
        lines=Lines(NU, np.array([80., 0., 135., 0., 135., 211., 20.]), strength),
        n_Texp=np.array([0.4, 0.5, 0.7, 0.3, 0.7, 0.48, 0.9]),
        alpha_ref=np.array([0.04, 0.05, 0.08, 0.03, 0.08, 0.067, 0.1]),
    )
    if not multi:
        kwargs["broadening_resolution"] = {"mode": "single", "value": None}
    kwargs.setdefault("manual_params", (100., 800., 500.))
    return OpaPremodit.from_snapshot(
        snap, GRID, diffmode=mode, profile_kernel=kernel, retain_line_map=track,
        **kwargs,
    )


@pytest.mark.parametrize("mode", [0, 1, 2])
@pytest.mark.parametrize("multi", [False, True])
def test_transpose_against_independent_rebuilds(mode, multi):
    opa = build(track=True, mode=mode, multi=multi)
    c = opa.lbd_coeff
    assert (c.shape[2] > 1) == multi
    np.testing.assert_array_equal(c, build(mode=mode, multi=multi).lbd_coeff)
    rng = np.random.default_rng(41)
    bar = rng.normal(size=c.shape)
    bar[1:] *= 1e19  # Exercise the linear terms alongside the log term.
    g = opa.lbd_log_strength_vjp(bar)
    occupied = np.isfinite(c[0])
    total = bar[0][occupied].sum() + np.vdot(bar[1:], c[1:])
    np.testing.assert_allclose(g.sum(), total, rtol=1e-12)
    np.testing.assert_array_equal(g[[1, 6]], 0.)
    np.testing.assert_allclose(g[2], 2 * g[4])
    np.testing.assert_array_equal(g, opa._line_map.pullback(c, bar, block_size=2))

    for v in [*np.eye(S.size), rng.normal(size=S.size)]:
        h = 1e-4
        plus, minus = [build(S * np.exp(step * v), mode=mode, multi=multi).lbd_coeff
                       for step in (h, -h)]
        delta = np.vdot(bar[0][occupied], plus[0][occupied] - minus[0][occupied])
        delta += np.vdot(bar[1:], plus[1:] - minus[1:])
        np.testing.assert_allclose(g @ v, delta / (2 * h), rtol=2e-8, atol=1e-9)


@pytest.mark.parametrize("kernel", ["analytic", "real_space"])
@pytest.mark.parametrize("mode", [0, 1, 2])
@pytest.mark.parametrize("multi", [False, True])
def test_transmission_through_xsmatrix(mode, kernel, multi):
    opa = build(track=True, mode=mode, kernel=kernel, multi=multi)
    temp, pressure = jnp.array([550., 950.]), jnp.array([0.1, 1.])
    c = jnp.asarray(opa.lbd_coeff)
    xs = opa.xsmatrix(temp, pressure)
    np.testing.assert_array_equal(xs, opa.xsmatrix(temp, pressure, lbd_coeff=c))

    def transmission(x):
        return jnp.mean(jnp.exp(-jnp.array([1e20, 3e20]) @ x))

    def objective(coeff):
        return transmission(opa.xsmatrix(temp, pressure, lbd_coeff=coeff))

    bar = jax.grad(objective)(c)
    g = opa.lbd_log_strength_vjp(bar)
    v = np.linspace(-0.5, 1., S.size)
    h = 1e-4
    plus, minus = [build(S * np.exp(step * v), mode=mode, kernel=kernel, multi=multi)
                   for step in (h, -h)]
    fd = (transmission(plus.xsmatrix(temp, pressure))
          - transmission(minus.xsmatrix(temp, pressure))) / (2 * h)
    assert abs(fd) > 1e-6
    np.testing.assert_allclose(g @ v, fd, rtol=1e-7)


def test_map_is_opt_in_and_not_serialized(tmp_path):
    opa = build(track=True)
    path = str(tmp_path / "opacity")
    saveopa(opa, path, format="npz")
    restored = OpaPremodit.from_saved_opa(path + ".npz")
    for plain in (build(), restored):
        np.testing.assert_array_equal(opa.lbd_coeff, plain.lbd_coeff)
        with pytest.raises(ValueError, match="retain_line_map"):
            plain.lbd_log_strength_vjp(np.zeros_like(plain.lbd_coeff))


def test_invalid_pullback_inputs():
    with pytest.raises(ValueError, match="nstitch"):
        build(track=True, nstitch=2)
    with pytest.raises(ValueError, match="positive"):
        build(np.zeros_like(S), track=True)
    with pytest.raises(ValueError, match="Unit density"):
        build(np.ones_like(S), track=True, manual_params=(100., 296., 500.))
    opa = build(track=True)
    with pytest.raises(ValueError, match="shape"):
        opa.lbd_log_strength_vjp(opa.lbd_coeff[0])
    with pytest.raises(ValueError, match="finite"):
        opa.lbd_log_strength_vjp(np.full_like(opa.lbd_coeff, np.nan))
    with pytest.raises(ValueError, match="float64"):
        opa.lbd_log_strength_vjp(np.zeros_like(opa.lbd_coeff, dtype=np.float32))
    with pytest.raises(ValueError, match="shape"):
        opa.xsmatrix(jnp.ones(1), jnp.ones(1), lbd_coeff=opa.lbd_coeff[0])


def test_tracking_requires_double_precision():
    jax.config.update("jax_enable_x64", False)
    with pytest.warns(UserWarning), pytest.raises(ValueError, match="64-bit"):
        build(track=True, allow_32bit=True)


@pytest.mark.parametrize("mode", [0, 1, 2])
@pytest.mark.parametrize("multi", [False, True])
def test_disk_pullback_matches_memory_one_read_per_column(tmp_path, monkeypatch, mode, multi):
    opa = build(track=True, mode=mode, multi=multi)
    bar = np.random.default_rng(12).normal(size=opa.lbd_coeff.shape)
    bar[1:] *= 1e19
    expected = opa.lbd_log_strength_vjp(bar)
    path = tmp_path / "lines.h5"
    save_line_map(opa, path, release=True)
    assert opa._line_map is None
    out = np.lib.format.open_memmap(tmp_path / "out.npy", mode="w+", dtype="f8", shape=S.shape)
    out.fill(np.nan)

    # Every per-line column must be sliced exactly once for each block.
    reads = {}
    original = h5py.Dataset.__getitem__

    def record(ds, key, **kwargs):
        if ds.name != "/neighbors":
            assert isinstance(key, slice)
            reads.setdefault(ds.name, []).append((key.start, key.stop))
        return original(ds, key, **kwargs)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", record)
    actual = opa.lbd_log_strength_vjp(bar, line_map_path=path, block_size=2, out=out)
    assert actual is out
    np.testing.assert_array_equal(out, expected)
    assert len(reads) == 6 + mode + 2 * multi
    assert all(v == [(0, 2), (2, 4), (4, 6)] for v in reads.values())


def test_disk_map_after_reload(tmp_path):
    opa = build(track=True, multi=True)
    path = tmp_path / "lines.h5"
    save_line_map(opa, path)
    saveopa(opa, str(tmp_path / "opacity"), format="npz")
    save_lbd(opa, tmp_path / "lbd.h5", metadata=dict(
        mol_name="CO", key_iso_ll="12C-16O__synthetic", DOI="synthetic",
        Date_ID="test", broadener="H2", valid_wavenumber_range=[1001., 1003.],
        provenance={"source": "synthetic test lines"},
    ))
    restored = OpaPremodit.from_saved_opa(str(tmp_path / "opacity.npz"))
    arrays, _ = load_lbd(tmp_path / "lbd.h5")
    temp, pressure = jnp.array([550., 950.]), jnp.array([0.1, 1.])

    def objective(c):
        return restored.xsmatrix(temp, pressure, lbd_coeff=c).sum()

    bar = jax.grad(objective)(jnp.asarray(restored.lbd_coeff))
    expected = opa.lbd_log_strength_vjp(bar)
    np.testing.assert_array_equal(
        restored.lbd_log_strength_vjp(bar, line_map_path=path, block_size=1), expected
    )
    np.testing.assert_array_equal(
        lbd_log_strength_vjp_from_file(np.asfortranarray(arrays["lbd_coeff"]), bar, path),
        expected,
    )


def test_line_map_rejects_wrong_lbd_and_invalid_file(tmp_path):
    opa = build(track=True)
    path = tmp_path / "map.h5"
    save_line_map(opa, path)
    bar = np.ones_like(opa.lbd_coeff)
    other = build(2 * S, track=True)
    with pytest.raises(ValueError, match="does not match"):
        other.lbd_log_strength_vjp(bar, line_map_path=path)
    with h5py.File(path, "r+") as f:
        value = f["strength"][2]
        f["strength"][2] = np.nan
    with pytest.raises(ValueError, match="strength"):
        opa.lbd_log_strength_vjp(bar, line_map_path=path, block_size=2)
    with h5py.File(path, "r+") as f:
        f["strength"][2] = value
        f["rows"][2] = f["rows"][1]
    with pytest.raises(ValueError, match="increasing"):
        opa.lbd_log_strength_vjp(bar, line_map_path=path, block_size=2)
    with h5py.File(path, "r+") as f:
        del f["weight_1"]
    with pytest.raises(ValueError, match="weight_1"):
        opa.lbd_log_strength_vjp(bar, line_map_path=path)
    with h5py.File(path, "r+") as f:
        f.attrs["schema_version"] = "2.0"
    with pytest.raises(ValueError, match="schema"):
        opa.lbd_log_strength_vjp(bar, line_map_path=path)


def test_line_map_write_failure_keeps_memory_map(tmp_path, monkeypatch):
    path = tmp_path / "map.h5"
    with pytest.raises(ValueError, match="retain_line_map"):
        save_line_map(build(), path)
    opa = build(track=True)
    save_line_map(opa, path)
    with pytest.raises(FileExistsError):
        save_line_map(opa, path, release=True)

    def fail(*args, **kwargs):
        raise OSError("interrupted write")

    monkeypatch.setattr(h5py.Group, "create_dataset", fail)
    with pytest.raises(OSError, match="interrupted"):
        save_line_map(opa, tmp_path / "broken.h5", release=True)
    assert opa._line_map is not None
    assert list(tmp_path.iterdir()) == [path]


def test_pullback_rejects_invalid_buffers_and_block_sizes():
    opa = build(track=True)
    bar = np.ones_like(opa.lbd_coeff)
    for size in (0, -1, 0.5, True):
        with pytest.raises(ValueError, match="block_size"):
            opa.lbd_log_strength_vjp(bar, block_size=size)
    for out in (np.zeros(1), np.zeros_like(S, dtype="f4"), bar.ravel()[:S.size]):
        with pytest.raises(ValueError, match="out"):
            opa.lbd_log_strength_vjp(bar, out=out)
    assert np.all(bar == 1.0)
