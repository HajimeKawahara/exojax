from exojax.test.emulate_mdb import mock_mdbHargreaves
from exojax.database.exomol.api import MdbExomol
from exojax.database.hargreaves.api import _set_wavenum_hargreaves
import numpy as np
import pandas as pd
import pytest

@pytest.mark.parametrize(
    "input_nurange, expected_output, expect_warning",
    [
        ([15820.0, 20040.0], (15820.0, 20040.0), False),
        (None, (0.0, 0.0), True),
        ([-np.inf, 20040.0], (None, 20040.0), False),
        ([15820., np.inf], (15820., None), False),
        ([-np.inf, np.inf], (None, None), False),
    ]
)
def test_set_wavenum(input_nurange, expected_output, expect_warning):
    if expect_warning:
        with pytest.warns(UserWarning, match="nurange=None."):
            result = _set_wavenum_hargreaves(input_nurange)
    else:
        result = _set_wavenum_hargreaves(input_nurange)
    assert result == expected_output

def test_line_strength_hargreaves():
    mdb = mock_mdbHargreaves()
    df = mdb.df
    Sij0 = df["Sij0"].values
    assert np.all(np.isfinite(Sij0))
    # Independently rescale the bundled CSV from 2200 K to 296 K using
    # scale=1/3, Q(2200)=11691.1386, Q(296)=215.3488, and the project hc/k.
    assert np.sum(Sij0) == pytest.approx(1.3015008918908924e-17, rel=1.0e-6, abs=0.0)


class VaexLikeFrame:
    def __init__(self, frame):
        self.frame = frame

    def to_pandas_df(self):
        return self.frame.copy()


@pytest.mark.parametrize("frame_type", ["pandas", "vaex_like", "vaex"])
def test_activate_with_exomol_extend(frame_type, tmp_path):
    hargreaves = mock_mdbHargreaves()
    exomol_lines = hargreaves.df.iloc[:2].copy()
    exomol_lines["nu_lines"] = [7000.0, 5000.0]
    exomol_lines["state_id"] = [10, 11]

    mdb = MdbExomol.__new__(MdbExomol)
    mdb.nurange = [6000.0, 8000.0]
    mdb.crit = 0.0
    mdb.elower_max = None
    mdb.Ttyp = 296.0
    mdb.T_gQT = [296.0, 2200.0]
    mdb.gQT = [215.3488, 11691.1386]
    mdb.gpu_transfer = False
    mdb.bkgdatm = "H2"
    mdb.broadf = False
    mdb.broad_file = tmp_path / "FeH.broad"
    mdb.broad_file.touch()
    mdb.broad_files = {mdb.bkgdatm: mdb.broad_file}
    mdb.alpha_ref_def, mdb.n_Texp_def = 0.07, 0.5
    mdb.engine = "vaex" if frame_type == "vaex" else "pytables"
    if frame_type == "vaex":
        vaex = pytest.importorskip("vaex")
        mdb.df = vaex.from_pandas(exomol_lines, copy_index=False)
    elif frame_type == "vaex_like":
        mdb.df = VaexLikeFrame(exomol_lines)
    else:
        mdb.df = exomol_lines
    original_df = mdb.df

    result = hargreaves.activate_with_exomol(mdb, extend=True)

    assert mdb.df is original_df
    assert isinstance(result.df, pd.DataFrame)
    assert len(result.df) == len(hargreaves.df) + len(exomol_lines)
    assert result.df.loc[result.df.nu_lines == 7000.0, "state_id"].iloc[0] == 10
    hargreaves_centers = hargreaves.df.nu_lines.between(6000.0, 8000.0, inclusive="neither")
    expected = np.sort(np.r_[hargreaves.df.nu_lines[hargreaves_centers], 7000.0])
    np.testing.assert_array_equal(result.nu_lines, expected)
