"""Check separable channel normalization, boundary cuts, and cardinal modes."""

from itertools import product

import numpy as np
import pytest

from volumential import rke_table_assembly as rta
from volumential.windowed_entry import separable_windowed_channel_entries


@pytest.mark.parametrize("dim,q", [(2, 3), (2, 4), (3, 3)])
def test_separable_channels_agree_with_duffy(dim, q):
    extent = 2.0
    table = rta._windowed_channel_skeleton(dim, q, 0, extent, 16.0, 0)
    orders = (160, 251) if q == 4 else (40, 121)
    ctx = rta._channel_duffy_context(table, *orders)
    # At the even production order choose the node nearest a corner.
    case = table.interaction_case_vecs.index((0,) * dim)
    target = 0 if q == 4 else (q**dim) // 2
    modes = [0, (q**dim) // 2, q**dim - 1]
    ctx = ctx._replace(
        entry_ids=np.arange(len(modes)),
        groups={
            (case, target): list(enumerate(modes)),
        },
    )
    values, _ = separable_windowed_channel_entries(
        table.find_target_point(target, case),
        dim=dim,
        q_order=q,
        p_star=6,
        source_box_extent=extent,
        window_theta=16,
    )
    evaluator = (
        rta._duffy_channel_entry_values_2d
        if dim == 2
        else rta._duffy_channel_entry_values_3d
    )
    for m in range(6):
        profile = rta._normalized_windowed_channel_profile(
            dim, m, (extent / 16) ** 2
        )
        ref = evaluator(ctx, profile)
        axes = np.asarray(ctx.mode_axes[modes])
        np.testing.assert_allclose(
            values[m][tuple(axes.T)], ref, atol=1.0e-12, rtol=0
        )


@pytest.mark.parametrize(
    "target",
    [(0.5, 0.5), (0.001, 0.37), (-0.012, 0.45), (0.0, 0.0), (-0.01, 0.3, 0.3)],
)
def test_cuts_and_nonself_targets(target):
    kw = {
        "dim": len(target),
        "q_order": 4,
        "p_star": 6,
        "source_box_extent": 1.0,
        "window_theta": 16,
    }
    full, count = separable_windowed_channel_entries(target, **kw)
    fine, fine_count = separable_windowed_channel_entries(
        target, quadrature_order=32, **kw
    )
    assert fine_count == 2 * count
    np.testing.assert_allclose(full, fine, atol=1.0e-13, rtol=0)
    partials = [
        separable_windowed_channel_entries(target, source_bounds=bounds, **kw)[0]
        for bounds in product(((0.0, 0.3), (0.3, 1.0)), repeat=len(target))
    ]
    np.testing.assert_allclose(sum(partials), fine, atol=1.0e-13, rtol=0)


@pytest.mark.parametrize("target", [(-1.4, 0.25), (0.15, 0.3, 2.4)])
def test_coarser_neighbor_matches_smooth_volume_quadrature(target):
    dim = len(target)
    values, _ = separable_windowed_channel_entries(
        target, dim=dim, q_order=3, p_star=6, source_box_extent=1.0, window_theta=4
    )
    # With the target more than a box width away, ordinary tensor Gauss
    # integration gives a smooth independent reference for constant density.
    nodes, weights = np.polynomial.legendre.leggauss(24)
    coords = np.stack(
        np.meshgrid(*([(1 + nodes) / 2] * dim), indexing="ij"), axis=-1
    )
    weights_nd = np.prod(np.meshgrid(*([weights / 2] * dim), indexing="ij"), axis=0)
    radius = np.linalg.norm(coords - target, axis=-1)
    for channel, result in enumerate(values):
        profile = rta._normalized_windowed_channel_profile(dim, channel, 1 / 16)
        expected = np.sum(weights_nd * profile(radius))
        np.testing.assert_allclose(result.sum(), expected, rtol=1e-10, atol=1e-17)


def test_separable_full_tables_and_partial_channel_cache(tmp_path, monkeypatch):
    from volumential import windowed_entry

    cache = tmp_path / "channels"
    kw = dict(root_extent=1.0, channel_builder="separable")
    expected = [
        -0.0010996334304348744 - 0.000864271455681777j,
        0.0029169896383208858 + 0.0007827326888344249j,
        0.0004122641555551641 - 0.001242955384785098j,
        0.0022597833254066387 + 0.0068727573903948885j,
    ]
    # Integrated against the full outgoing kernel with orders 220/321 in #242.
    full, cert = rta.assemble_windowed_parameterized_table(
        cache, 2, "Helmholtz", 4, 8, **kw
    )
    assert cert["channel_builder"] == "separable"
    assert cert["channel_builder_requested"] == "separable"
    assert cert["channel_quadrature_orders"] == {"heat": 16}
    np.testing.assert_allclose(
        full.get_entry_data_for_full_indices(np.array([0, 42, 500, 4191])),
        expected,
        atol=1e-12,
        rtol=0,
    )

    files = sorted(tmp_path.glob("*.windowed/*.npz"))
    assert len(files) == 6
    with np.load(files[2]) as stored:
        assert stored["key_channel_builder"].item() == "separable"
        assert stored["key_m"].item() == 2
    files[2].write_bytes(b"interrupted write")
    recovered, _ = rta.assemble_windowed_parameterized_table(
        cache, 2, "Helmholtz", 4, 8, **kw
    )
    np.testing.assert_array_equal(
        recovered.get_reduced_table_data()[1], full.get_reduced_table_data()[1]
    )
    with np.load(files[2]) as repaired:
        assert repaired["key_m"].item() == 2

    def unexpected_rebuild(*args, **kwargs):
        pytest.fail("an intact separable channel was rebuilt")

    monkeypatch.setattr(
        windowed_entry, "separable_windowed_channel_entries", unexpected_rebuild
    )
    damped, cert = rta.assemble_windowed_damped_table(cache, 2, 4, -64, **kw)
    assert cert["channel_builder"] == "separable"
    np.testing.assert_allclose(
        damped.get_reduced_table_data()[1],
        full.get_reduced_table_data()[1],
        atol=1e-13,
        rtol=0,
    )

    # Same cache path and physical geometry, different quadrature and records.
    _, duffy = rta.assemble_windowed_parameterized_table(
        cache, 2, "Yukawa", 4, 1, p_star=1, root_extent=1.0,
        channel_builder="duffy",
    )
    assert duffy["channel_builder"] == "duffy"
    assert duffy["channel_builder_requested"] == "duffy"
    assert duffy["channel_quadrature_orders"] == {"regular": 48, "radial": 61}
    assert len(list(tmp_path.glob("*.windowed/*.npz"))) == 7


@pytest.mark.parametrize(
    "options",
    [
        {"channel_builder": "other"},
        {"channel_builder": "separable", "chan_radial_order": 61},
        {"channel_builder": "separable", "window_theta": 2.0},
    ],
)
def test_complete_channel_builder_rejects_incompatible_options(tmp_path, options):
    with pytest.raises(
        ValueError, match=r"channel_builder|Duffy quadrature|separable channels"
    ):
        rta.assemble_windowed_parameterized_table(
            tmp_path / "channels", 2, "Yukawa", 4, 1, **options
        )
    assert not (tmp_path / "channels.windowed").exists()


def test_explicit_separable_still_refuses_high_order(tmp_path):
    for assemble, args in (
        (rta.assemble_windowed_parameterized_table, (2, "Yukawa", 7, 1.0)),
        (rta.assemble_windowed_damped_table, (2, 7, 1.0)),
    ):
        with pytest.raises(ValueError, match="separable channels require"):
            assemble(tmp_path / "channels", *args, channel_builder="separable")
    assert not (tmp_path / "channels.windowed").exists()


@pytest.mark.parametrize(
    ("builder", "q_order", "window_theta", "orders", "expected"),
    [
        ("auto", 4, 16.0, (None, None), "separable"),
        ("auto", 1, 16.0, (None, None), "separable"),
        ("auto", 6, 4.0, (None, None), "separable"),
        ("auto", 7, 16.0, (None, None), "duffy"),
        ("auto", 4, 3.999, (None, None), "duffy"),
        ("auto", 4, 2.0, (None, None), "duffy"),
        ("auto", 4, 16.0, (48, 61), "duffy"),
        ("auto", 4, 16.0, (48, None), "duffy"),
        ("auto", 4, 16.0, (None, 61), "duffy"),
        ("duffy", 4, 16.0, (None, None), "duffy"),
        ("separable", 4, 16.0, (None, None), "separable"),
        # an explicit builder is passed through; the assembler refuses it
        ("separable", 7, 16.0, (None, None), "separable"),
    ],
)
def test_resolve_channel_builder(builder, q_order, window_theta, orders, expected):
    assert rta._resolve_channel_builder(
        builder, q_order, window_theta, *orders
    ) == expected


def test_resolve_channel_builder_rejects_unknown_names():
    for builder in ("other", "Auto", None):
        with pytest.raises(ValueError, match="'auto', 'duffy' or 'separable'"):
            rta._resolve_channel_builder(builder, 4, 16.0, None, None)


@pytest.fixture(scope="module")
def auto_channel_cache(tmp_path_factory):
    # One cache for the whole module: the parameterized and damped entry
    # points share every channel family (zeta = 1 is the Yukawa ray).
    return tmp_path_factory.mktemp("auto-builder") / "channels.sqlite"


def _assemble_2d_yukawa_ray(entry_point, cache, q_order, **options):
    common = dict(root_extent=1.0, p_star=1, **options)
    if entry_point == "parameterized":
        return rta.assemble_windowed_parameterized_table(
            cache, 2, "Yukawa", q_order, 1.0, **common
        )
    return rta.assemble_windowed_damped_table(cache, 2, q_order, 1.0, **common)


@pytest.mark.parametrize("entry_point", ["parameterized", "damped"])
@pytest.mark.parametrize(
    ("q_order", "options", "builder", "quadrature"),
    [
        (4, {}, "separable", {"heat": 16}),
        (7, {}, "duffy", {"regular": 48, "radial": 61}),
        (4, {"window_theta": 2.0}, "duffy", {"regular": 48, "radial": 61}),
        (
            4,
            {"chan_regular_order": 6, "chan_radial_order": 15},
            "duffy",
            {"regular": 6, "radial": 15},
        ),
    ],
)
def test_auto_channel_builder_is_the_default(
    auto_channel_cache, entry_point, q_order, options, builder, quadrature
):
    _, cert = _assemble_2d_yukawa_ray(
        entry_point, auto_channel_cache, q_order, **options
    )
    assert cert["channel_builder"] == builder
    assert cert["channel_builder_requested"] == "auto"
    assert cert["channel_quadrature_orders"] == quadrature


@pytest.mark.parametrize("entry_point", ["parameterized", "damped"])
@pytest.mark.parametrize(
    ("options", "builder"),
    [
        ({}, "separable"),
        ({"chan_regular_order": 6, "chan_radial_order": 15}, "duffy"),
    ],
)
def test_auto_channel_builder_matches_the_explicit_builder(
    auto_channel_cache, entry_point, options, builder
):
    auto, cert = _assemble_2d_yukawa_ray(
        entry_point, auto_channel_cache, 4, **options
    )
    explicit, explicit_cert = _assemble_2d_yukawa_ray(
        entry_point, auto_channel_cache, 4, channel_builder=builder, **options
    )
    assert explicit_cert["channel_builder"] == builder
    assert explicit_cert["channel_builder_requested"] == builder
    assert cert["channel_quadrature_orders"] == (
        explicit_cert["channel_quadrature_orders"]
    )
    auto_ids, auto_values = auto.get_reduced_table_data()
    ids, values = explicit.get_reduced_table_data()
    np.testing.assert_array_equal(auto_ids, ids)
    np.testing.assert_array_equal(auto_values, values)


def test_complete_3d_separable_table_against_independent_volume_integrals(tmp_path):
    table, cert = rta.assemble_windowed_parameterized_table(
        tmp_path / "channels",
        3,
        "Helmholtz",
        3,
        8.0,
        root_extent=1.0,
        channel_builder="separable",
    )
    assert cert["channel_quadrature_orders"] == {"heat": 16}
    assert len(table.get_reduced_entry_ids()) == 2510
    # Direct full-kernel integration on face pyramids and Gauss subboxes,
    # one case in each coarser / same-size / finer / self contact class.
    values = table.get_entry_data_for_full_indices(
        np.array([377, 12041, 22004, 50665])
    )
    np.testing.assert_allclose(
        values,
        [
            -0.00286163658213359 - 0.002770746028863601j,
            -0.0032840890139662184 + 0.003213805584275269j,
            -0.00837276480252724 + 0.014449010383233249j,
            -0.005097126300433106 + 0.03656293227232106j,
        ],
        atol=1e-12,
        rtol=0,
    )
