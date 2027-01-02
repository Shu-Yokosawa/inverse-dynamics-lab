import json

import numpy as np
import pytest

from openarm_inertia import composite, inspect_links


def link(name, mass=1, diagonal=(1, 2, 2), xy=0, origin=""):
    x, y, z = diagonal
    return f"""<link name="{name}"><inertial>{origin}<mass value="{mass}"/>
        <inertia ixx="{x}" iyy="{y}" izz="{z}" ixy="{xy}" ixz="0" iyz="0"/>
        </inertial></link>"""


def joint(parent, child, origin="", kind="fixed"):
    return f"""<joint name="{parent}_{child}" type="{kind}"><parent link="{parent}"/>
        <child link="{child}"/>{origin}</joint>"""


def robot(*parts):
    return ("<robot name='synthetic'>" + "".join(parts) + "</robot>").encode()


def test_principal_values_and_absolute_and_relative_triangle_tolerances():
    urdf = robot(
        "<link name='empty'/>", link("rotated", 2, (2, 2, 4.2), xy=1),
        link("zero", 0), link("singular", 1, (1, 1, 1), xy=1),
        link("relative", 1, (1, 1, 2 + 1.5e-9)),
        link("absolute", 1, (1e-6, 1e-6, 2e-6 + 9e-13)),
        link("outside", 1, (1e-6, 1e-6, 2e-6 + 1.1e-12)),
    )
    report = inspect_links(urdf)
    json.dumps(report, allow_nan=False)
    assert "empty" not in report
    np.testing.assert_allclose(report["rotated"]["principal_kg_m2"], [1, 3, 4.2])
    assert report["rotated"]["triangle_excess"] == pytest.approx(0.2)
    assert {name for name, row in report.items() if row["passed"]} == {"relative", "absolute"}


def test_fixed_chain_and_inertial_rotations_and_parallel_axis():
    quarter = np.pi / 2
    urdf = robot(
        link("root"), "<link name='adapter'/>",
        link("tip", 3, (2, 3, 4), xy=0.5, origin=f'<origin xyz="0 0 1" rpy="{quarter} 0 0"/>'),
        link("moving", 10), link("downstream", 20),
        joint("root", "adapter", f'<origin xyz="1 0 0" rpy="0 0 {quarter}"/>'),
        joint("adapter", "tip", f'<origin xyz="1 0 0" rpy="0 {quarter} 0"/>'),
        joint("root", "moving", kind="prismatic"), joint("moving", "downstream"),
    )
    mass, com, tensor = composite(urdf, "root")
    assert mass == 4
    # The two COMs are (0,0,0) and (1,2,0). Their reduced mass is 3/4.
    np.testing.assert_allclose(com, [0.75, 1.5, 0], atol=1e-14)
    expected = [[8, -1.5, 0], [-1.5, 5.75, -0.5], [0, -0.5, 7.75]]
    np.testing.assert_allclose(tensor, expected, rtol=0, atol=1e-14)
    np.testing.assert_allclose(composite(urdf, "tip")[1], [0, 0, 1])


def test_keep_triangle_violations_in_branched_composite():
    urdf = robot("<link name='base'/>", link("a", 1, (1, 1, 3)), link("b"),
                 joint("base", "a"), joint("base", "b"))
    assert not inspect_links(urdf)["a"]["passed"]
    mass, _, tensor = composite(urdf, "base")
    assert mass == 2
    np.testing.assert_array_equal(tensor, np.diag([2, 3, 5]))


@pytest.mark.parametrize("bad", [
    b"<robot>", robot(link("a", mass="nan")), robot(link("a", xy="inf")),
    robot(link("a", origin='<origin xyz="0 1"/>')),
    robot(link("a", origin='<origin rpy="0 NaN 1"/>')),
    robot(link("a").replace('ixz="0"', "")), robot(link("a"), link("a")),
    robot(link("a"), joint("a", "missing")),
    robot(link("a"), link("b"), joint("a", "b"), joint("b", "a")),
    robot(link("a"), link("b"), link("c"), joint("a", "c"), joint("b", "c")),
])
def test_reject_nonfinite_or_malformed_urdf(bad):
    with pytest.raises(ValueError):
        inspect_links(bad)
    with pytest.raises(ValueError):
        composite(bad, "a")


def test_reject_absent_link_or_massless_subtree():
    urdf = robot("<link name='a'/>")
    for name in ("a", "b"):
        with pytest.raises(ValueError):
            composite(urdf, name)
