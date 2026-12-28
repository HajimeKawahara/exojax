"""Compare the JAX coupling to the imported Planetlib relations."""

from pathlib import Path

import numpy as np
import pytest

from exojax.opacity.line_mixing import meg_coupling
from exojax.utils.constants import hcperk


def test_line_mixing_population_transform(isolated_test_environment):
    pytest.importorskip("mceg.schema_v06")
    mceg = pytest.importorskip("mceg")
    sp = pytest.importorskip("sympy")
    contract = mceg.load_contract(
        Path(__file__).resolve().parents[2] / "mceg/contracts/line_mixing.yaml"
    )
    rhs = {
        e.id.rsplit(".", 1)[-1]: mceg.to_sympy(e.sympy).rhs for e in contract.equations
    }
    # The higher state comes first. Column zero supplies the downward rate.
    energies, weights = np.array([5055.6, 4862.7]), np.array([103, 101])
    i, j = sp.symbols("i j")
    E, g, K, rho = map(sp.Function, ("E", "g", "K", "rho"))
    coupling = rhs["coupling"].xreplace(
        {
            K(i, j): rhs["downward"],
            rho(i): rhs["population"].subs(j, i),
            rho(j): rhs["population"],
        }
    )
    values = {E(i): energies[1], E(j): energies[0], g(i): weights[1], g(j): weights[0]}
    params = dict(T=1300.0, P=2.0, a1=0.003, a2=2, a3=1, a4=2)
    values.update({sp.Symbol(k): v for k, v in dict(c2=hcperk, **params).items()})
    expected = float(coupling.subs(values))
    matrix = meg_coupling(elower=energies, g_lower=weights, **params)
    np.testing.assert_allclose(matrix, [[0, expected], [expected, 0]], rtol=1e-12)
