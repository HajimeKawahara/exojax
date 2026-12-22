R-branch and P-branch of CO
===========================

In this tutorial, we learn R and P branches of carbon monooxide. Let’s
start from ploting the cross section of CO in 1900-2300 cm-1.

.. code:: ipython3

    from jax import config
    config.update("jax_enable_x64", True)
    from exojax.database.exomol.api import MdbExomol
    from exojax.utils.grids import wavenumber_grid
    nus,wave,resolution = wavenumber_grid(1900.0,2300.0,150000,xsmode="lpf")


.. parsed-literal::

    2024-10-02 10:29:55.853116: W external/xla/xla/service/gpu/nvptx_compiler.cc:765] The NVIDIA driver's CUDA version is 12.2 which is older than the ptxas CUDA version (12.6.20). Because the driver is older than the ptxas version, XLA is disabling parallel compilation, which may slow down compilation. You should update your NVIDIA driver or use the NVIDIA-provided CUDA forward compatibility packages.


.. parsed-literal::

    xsmode =  lpf
    xsmode assumes ESLOG in wavenumber space: xsmode=lpf
    ======================================================================
    The wavenumber grid should be in ascending order.
    The users can specify the order of the wavelength grid by themselves.
    Your wavelength grid is in ***  descending  *** order
    ======================================================================


Here, we use Exomol as the database of CO, excluding weak lines (see
crit option). The number of the lines is only 565.

.. code:: ipython3

    co_path = ".database/CO/12C-16O/Li2015"
    mdb = MdbExomol(co_path, nus, crit=1.e-25, optional_quantum_states=True)
    print(len(mdb.nu_lines))


.. parsed-literal::

    /home/kawahara/exojax/src/exojax/utils/molname.py:197: FutureWarning: e2s will be replaced to exact_molname_exomol_to_simple_molname.
      warnings.warn(
    /home/kawahara/exojax/src/exojax/utils/molname.py:91: FutureWarning: exojax.utils.molname.exact_molname_exomol_to_simple_molname will be replaced to radis.api.exomolapi.exact_molname_exomol_to_simple_molname.
      warnings.warn(
    /home/kawahara/exojax/src/exojax/utils/molname.py:91: FutureWarning: exojax.utils.molname.exact_molname_exomol_to_simple_molname will be replaced to radis.api.exomolapi.exact_molname_exomol_to_simple_molname.
      warnings.warn(


.. parsed-literal::

    HITRAN exact name= (12C)(16O)
    radis engine =  vaex
    		 => Downloading from http://www.exomol.com/db/CO/12C-16O/Li2015/12C-16O__Li2015.def
    		 => Downloading from http://www.exomol.com/db/CO/12C-16O/Li2015/12C-16O__Li2015.pf
    		 => Downloading from http://www.exomol.com/db/CO/12C-16O/Li2015/12C-16O__Li2015.states.bz2
    		 => Downloading from http://www.exomol.com/db/CO/12C-16O/12C-16O__H2.broad
    		 => Downloading from http://www.exomol.com/db/CO/12C-16O/12C-16O__He.broad
    		 => Downloading from http://www.exomol.com/db/CO/12C-16O/12C-16O__air.broad
    Note: Caching states data to the vaex format. After the second time, it will become much faster.
    Molecule:  CO
    Isotopologue:  12C-16O
    Background atmosphere:  H2
    ExoMol database:  None
    Local folder:  /home/kawahara/CO/12C-16O/Li2015
    Transition files: 
    	 => File 12C-16O__Li2015.trans
    		 => Downloading from http://www.exomol.com/db/CO/12C-16O/Li2015/12C-16O__Li2015.trans.bz2
    		 => Caching the *.trans.bz2 file to the vaex (*.h5) format. After the second time, it will become much faster.
    		 => You can deleted the 'trans.bz2' file by hand.
    Broadening code level: a0
    565


Because the number of the lines is small, we use LPF as the opacity
calculator. We assume T=1300K and P=1bar.

.. code:: ipython3

    from exojax.database.core.line_strength import line_strength
    from exojax.opacity.initspec import init_lpf
    from exojax.database.core.broadening import doppler_sigma, gamma_exomol, gamma_natural
    from exojax.database import molinfo 
    from exojax.opacity.lpf.lpf import xsvector
    from exojax.utils.constants import Tref_original
    
    Mmol = molinfo.molmass("CO")  # molecular weight
    Tfix = 1300.0
    Pfix = 1.0
    
    numatrix = init_lpf(mdb.nu_lines, nus)  # initialization of LPF
    qt = mdb.qr_interp(Tfix, Tref_original)  # partition function ratio
    Sij = line_strength(
        Tfix, mdb.logsij0, mdb.nu_lines, mdb.elower, qt, Tref_original
    )  # line strength
    sigmaD = doppler_sigma(mdb.nu_lines, Tfix, Mmol)  # Doppler width
    gammaL = gamma_exomol(Pfix, Tfix, mdb.n_Texp, mdb.alpha_ref) + gamma_natural(
        mdb.A
    )  # Lorentz width
    
    xsv = xsvector(numatrix, sigmaD, gammaL, Sij)  # compute cross section!

.. code:: ipython3

    import matplotlib.pyplot as plt
    fig=plt.figure(figsize=(15,4))
    plt.plot(nus,xsv)




.. parsed-literal::

    [<matplotlib.lines.Line2D at 0x7f00bbfd9340>]




.. image:: branch_files/branch_7_1.png


This is a typical pattern of absorption for a diatomic molecule. These
lines are gerenated by the so-called rotational-vibration transitions:

:math:`\nu_{n,J} = \nu_n + \nu_J`

where :math:`\nu_n` is the vibration energy level and :math:`\nu_J` is
the rotational energy level. Recall the energy levels by a rigid
rotation you learned at quantum physics is written as

:math:`\nu_J = B J (J+1)`

where :math:`B = \frac{h}{8 \pi^2 \mu r^2 c} J(J+1)`, just in case. The
selection rule allows :math:`\Delta J = J_{upper} - J_{lower} = \pm 1`.
:math:`\Delta J = 1` is called the R-branch, while :math:`\Delta J = -1`
is the P-branch. Then, the line center of the R-branch as a function of
the upper :math:`J` (:math:`J_{upper}`) is

:math:`\hat{\nu}^R_{J_{upper}} = \nu_n + (\nu_{J_{upper}} - \nu_{J_{upper}-1}) = \nu_n + 2 B J_{upper}`
(1)

So, ideally, we will see a constant increase of the line center as
:math:`J_{upper}` value. Similaly, On the other hand, we will see a
constant decrease for the P-branch as :math:`J_{upper}`.

:math:`\hat{\nu}^P_{J_{upper}} = \nu_n + (\nu_{J_{upper}-1} - \nu_{J_{upper}}) = \nu_n - 2 B J_{upper}`
(2)

Let’s check :math:`\Delta J` in mdb:

.. code:: ipython3

    import matplotlib.pyplot as plt
    jj = mdb.jupper - mdb.jlower
    
    import numpy as np
    print(np.unique(jj))


.. parsed-literal::

    [-1  1]


Yes, we have the lines only with :math:`\Delta J = \pm 1`. Let’s plot
them separately, using the masking.

.. code:: ipython3

    mask_R = jj == 1.0
    numatrix = init_lpf(mdb.nu_lines[mask_R],nus)
    xsv_R=xsvector(numatrix,sigmaD[mask_R],gammaL[mask_R],Sij[mask_R])
    
    mask_P = jj == -1.0
    numatrix = init_lpf(mdb.nu_lines[mask_P],nus)
    xsv_P=xsvector(numatrix,sigmaD[mask_P],gammaL[mask_P],Sij[mask_P])

We can see that the left and right peaks correspond to the R- and P-
branches, respectively! The line centers as a function of
:math:`J_{upper}` in the lower panel is what we expected in Equations
(1) and (2)!

.. code:: ipython3

    #c=["black","gray"]
    c=["C0","C1"]
    scale=10**-18
    fig=plt.figure(figsize=(15,8))
    ax = fig.add_subplot(211)
    plt.plot(nus,xsv_R/scale,color=c[0],lw=3, label="R - branch, $\Delta J = 1$")
    plt.plot(nus,xsv_P/scale,color=c[1], label="P - branch, $\Delta J = -1$")
    plt.ylabel("cross section (cm2) $\\times 10^{-18}$",fontsize=16)
    plt.legend(fontsize=16)
    plt.tick_params(labelsize=16)
    plt.xlim(nus[0],nus[-1])
    
    ax = fig.add_subplot(212)
    plt.plot(mdb.nu_lines[mask_R],mdb.jupper[mask_R],".",color=c[0], label="R - branch, $\Delta J = 1$")
    plt.plot(mdb.nu_lines[mask_P],mdb.jupper[mask_P],"+",color=c[1], label="P - branch, $\Delta J = -1$")
    plt.legend(fontsize=16)
    plt.tick_params(labelsize=16)
    plt.xlim(nus[0],nus[-1])
    plt.xlabel("wavenumber (cm-1)",fontsize=16)
    plt.ylabel("$J_{upper}$",fontsize=18)
    
    #plt.savefig("rpbranch.png", bbox_inches="tight", pad_inches=0.0)
    plt.show()



.. image:: branch_files/branch_13_0.png


CO band head in K-band
----------------------

We are (?) exoplanet astronomers! Check the famous CO bandhead at 2.3
micron!

.. code:: ipython3

    nus,wave,resolution = wavenumber_grid(22900.0,23900.0,100000,unit="AA",xsmode="lpf")
    mdb = MdbExomol(co_path, nus, crit=1.e-30, optional_quantum_states=True,
                    inherit_dataframe=True)
    print(len(mdb.nu_lines))


.. parsed-literal::

    xsmode =  lpf
    xsmode assumes ESLOG in wavenumber space: xsmode=lpf
    ======================================================================
    The wavenumber grid should be in ascending order.
    The users can specify the order of the wavelength grid by themselves.
    Your wavelength grid is in ***  descending  *** order
    ======================================================================
    HITRAN exact name= (12C)(16O)
    radis engine =  vaex
    Molecule:  CO
    Isotopologue:  12C-16O
    Background atmosphere:  H2
    ExoMol database:  None
    Local folder:  /home/kawahara/CO/12C-16O/Li2015
    Transition files: 
    	 => File 12C-16O__Li2015.trans
    Broadening code level: a0


.. parsed-literal::

    /home/kawahara/exojax/src/exojax/utils.grids.py:63: UserWarning: Both input wavelength and output wavenumber are in ascending order.
      warnings.warn(
    /home/kawahara/exojax/src/exojax/utils/molname.py:197: FutureWarning: e2s will be replaced to exact_molname_exomol_to_simple_molname.
      warnings.warn(
    /home/kawahara/exojax/src/exojax/utils/molname.py:91: FutureWarning: exojax.utils.molname.exact_molname_exomol_to_simple_molname will be replaced to radis.api.exomolapi.exact_molname_exomol_to_simple_molname.
      warnings.warn(
    /home/kawahara/exojax/src/exojax/utils/molname.py:91: FutureWarning: exojax.utils.molname.exact_molname_exomol_to_simple_molname will be replaced to radis.api.exomolapi.exact_molname_exomol_to_simple_molname.
      warnings.warn(


.. parsed-literal::

    323


.. parsed-literal::

    /home/kawahara/exojax/src/radis/radis/api/exomolapi.py:685: AccuracyWarning: The default broadening parameter (alpha = 0.07 cm^-1 and n = 0.5) are used for J'' > 80 up to J'' = 95
      warnings.warn(


.. code:: ipython3

    numatrix = init_lpf(mdb.nu_lines, nus)  # initialization of LPF
    qt = mdb.qr_interp(Tfix, Tref_original)  # partition function ratio
    Sij = line_strength(
        Tfix, mdb.logsij0, mdb.nu_lines, mdb.elower, qt, Tref_original
    )  # line strength
    sigmaD = doppler_sigma(mdb.nu_lines, Tfix, Mmol)  # Doppler width
    gammaL = gamma_exomol(Pfix, Tfix, mdb.n_Texp, mdb.alpha_ref) + gamma_natural(
        mdb.A
    )  # Lorentz width

.. code:: ipython3

    jj = mdb.jupper - mdb.jlower
    print(np.unique(jj))


.. parsed-literal::

    [-1  1]


.. code:: ipython3

    mask_R = jj == 1.0
    numatrix = init_lpf(mdb.nu_lines[mask_R],nus)
    xsv_R=xsvector(numatrix,sigmaD[mask_R],gammaL[mask_R],Sij[mask_R])
    
    mask_P = jj == -1.0
    numatrix = init_lpf(mdb.nu_lines[mask_P],nus)
    xsv_P=xsvector(numatrix,sigmaD[mask_P],gammaL[mask_P],Sij[mask_P])


We can visualize how the bandhead would appear! So… the rigid rotation
approximation is no longer valid for higher :math:`J_{upper}`, which
creates the bandhead. This is because a faster rotation increases the
molecular distance, :math:`r`, due to the centrifugal force then
decreases the rotational constant
:math:`B = \frac{h}{8 \pi^2 \mu r^2 c} J(J+1)`. It makes the dependence
of :math:`J_{upper}` on Equation (1) weaker than linear, and at some
point, reverses it. This critical point corresonds to the band head in
the R branch.

.. code:: ipython3

    #c=["black","gray"]
    c=["C0","C1"]
    scale=10**-18
    fig=plt.figure(figsize=(15,8))
    ax = fig.add_subplot(211)
    plt.plot(wave,xsv_R/scale,color=c[0],lw=3, label="R - branch, $\Delta J = 1$")
    plt.plot(wave,xsv_P/scale,color=c[1], label="P - branch, $\Delta J = -1$")
    plt.ylabel("cross section (cm2) $\\times 10^{-18}$",fontsize=16)
    plt.legend(fontsize=16)
    plt.tick_params(labelsize=16)
    #plt.xlim(wave[0],wave[-1])
    ax = fig.add_subplot(212)
    plt.plot(1.e8/mdb.nu_lines[mask_R],mdb.jupper[mask_R],".",color=c[0], label="R - branch, $\Delta J = 1$")
    plt.plot(1.e8/mdb.nu_lines[mask_P],mdb.jupper[mask_P],"+",color=c[1], label="P - branch, $\Delta J = -1$")
    plt.legend(fontsize=16)
    plt.tick_params(labelsize=16)
    #plt.xlim(wave[0],wave[-1])
    plt.xlabel("wavelength ($\\AA$)",fontsize=16)
    plt.ylabel("$J_{upper}$",fontsize=18)
    #plt.savefig("bandhead.png", bbox_inches="tight", pad_inches=0.0)
    plt.show()



.. image:: branch_files/branch_21_0.png


Collisional line mixing at the CO bandhead
------------------------------------------

The R branch turns around at R(51). In Li2015, R(50) and R(51) lie only
0.010711 inverse centimetres apart. Adding independent Voigt profiles
already accounts for their overlap. A collision can also transfer optical
coherence between transitions. This redistributes absorption across the
group, even when the individual pressure widths stay fixed.

Select lines by their quantum numbers because two different lower J values
can occur close together in wavenumber. Load the optional states when
building the ExoMol cache so both vibrational labels are available.

.. code:: ipython3

    from exojax.opacity.line_mixing import delta_xsvector, meg_coupling

    df = mdb.df[mdb.df_load_mask]
    keep = ((df.v_l == 0) & (df.v_u == 2) & (df.jupper == df.jlower + 1)
            & (df.jlower >= 40) & (df.jlower <= 65))
    ix = np.flatnonzero(keep.values)
    J = mdb.jlower[ix]
    np.testing.assert_array_equal(np.sort(J), np.arange(40, 66))

    nu0 = mdb.nu_lines[ix]
    strength = Sij[ix]
    width = gamma_exomol(Pfix, Tfix, mdb.n_Texp[ix], mdb.alpha_ref[ix])
    doppler = doppler_sigma(nu0, Tfix, mdb.molmass)

Use the exponential gap limit of the modified exponential gap (MEG)
law. The lower statistical weight is 2J + 1 for this isotopologue.
The rate scale below is an illustrative fraction of the H2 width per
bar. It has no laboratory calibration for this band. The function sets
the reverse rates by detailed balance and returns a symmetric coupling
matrix with a zero diagonal.

.. code:: ipython3

    f = 0.05
    a1 = f * 0.0688 * (296.0 / Tfix)**0.65
    C = meg_coupling(Tfix, Pfix, mdb.elower[ix], 2 * J + 1, a1)
    grid = np.linspace(4359.45, 4360.35, 1200)
    independent = xsvector(init_lpf(nu0, grid), doppler, width, strength)
    delta = delta_xsvector(grid, nu0, np.sqrt(strength), doppler, width, C)
    mixed = independent + delta

.. code:: ipython3

    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(8, 5), sharex=True, height_ratios=(2, 1), layout="constrained"
    )
    wavelength_um = 1e4 / grid
    top.plot(wavelength_um, independent * 1e21, color="#195990", lw=2.3, label="Without line mixing")
    top.plot(wavelength_um, mixed * 1e21, color="#d04713", lw=1.8, ls="--", label="With line mixing")
    top.set_title(rf"CO  $2\leftarrow0$     R(40)–R(65)     1300 K     1 bar     $f={f:g}$", loc="left")
    top.set_ylabel(r"$\sigma$  ($10^{-21}$ cm$^2$/molecule)")
    top.legend(frameon=False)
    bottom.axhline(0, color="0.5", lw=0.8)
    bottom.plot(wavelength_um, delta * 1e23, color="#157565", lw=1.7)
    bottom.set_ylabel(r"$\Delta\sigma$  ($10^{-23}$ cm$^2$/molecule)")
    bottom.set_xlabel(r"Rest wavelength ($\mu$m)")
    bottom.ticklabel_format(useOffset=False)
    bottom.set_xlim(wavelength_um[-1], wavelength_um[0])
    for ax in (top, bottom):
        ax.spines[["top", "right"]].set_visible(False)
    plt.show()

.. image:: ../figures/co_line_mixing.png
   :alt: Mixed and independent CO profiles and their signed difference at 1300 K and 1 bar.

Try setting f to zero. The correction vanishes point by point. The signed
difference can be negative, so add it to the cross section before converting
to optical depth. For PreMODIT, keep the full list, evaluate the correction
on the same grid in every layer and add it once. Use the same isotope, line
strengths, widths and mass in both calculations.

.. math::

   \sigma_{\rm total} = \sigma_{\rm PreMODIT}
   + \left(\sigma_{\rm group}^{\rm mix}
   - \sigma_{\rm group}^{\rm independent}\right).

To apply this to another band or molecule, supply the corresponding
line group, signed square roots of the strengths and a compatible
coupling matrix. The solver infers the matrix size from the lines.

The example ``examples/luh16a_line_mixing.py`` fits two models to the same CRIRES pixels,
following the power-law ExoMol case of `Yama et al. (2026) <https://arxiv.org/abs/2511.23018>`_.
It fixes the temperature profile and fits the other parameters separately.
The left column predicts the bandhead from surrounding pixels. The right
column includes the bandhead in the fit. Both panels show the physical
spectra before any correlated noise correction. The bottom row includes
the effect of refitting the other parameters.

.. image:: ../figures/luh16a_line_mixing.png
   :alt: CO bandhead with and without line mixing in Luhman 16A.
