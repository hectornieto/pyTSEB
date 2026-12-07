import numpy as np
from pyTSEB.TSEB import _check_default_parameter_size
from pyTSEB import meteo_utils as met
from pyTSEB import resistances as res
from pyTSEB import net_radiation as rad
import logging
logger = logging.getLogger(__name__)

# Convert from microEinstein to Watt
MUEINSTEIN_2_WATT = 0.219
# universal gas constant
GAS_CONSTANT = 8.314  # (J/K mol)
# intercellular O2 mol fraction (mmol mol-1)
OI = 210.
# Conductance ratios between CO2 and H2O
GV_GC_RATIO = 1.6
GV_GC_RATIO_CONV = 1.37
FILL_DATA = 9999.
N_ELEMENTS_CI = 1000
CO2_MOLAR_WEIGHT = 44
C_MOLAR_WEIGHT = 12.011

DEFAULT_C_KC = (404.9, 79430.0)  # Bonan2011
DEFAULT_C_KO = (278.4, 36380.0)  # Bonan2011
DEFAULT_C_TES = (42.75, 37830.0)  # Bonan2011
DEFAULT_C_VCX = (84.2, 65330.0, 149250.0, 485.0)  # Bonan2011
DEFAULT_C_RD = (0.015 * DEFAULT_C_VCX[0], 46390.0, 150650.0, 490.0)  # Bonan2011
DEFAULT_C_JX = (1.97 * DEFAULT_C_VCX[0], 43540.0, 152040.0, 495.0)  # Bonan2011
DEFAULT_C_TPU = (21.46, 53.100e3, 150650.0, 490.0)  # Bonan2011
A_GS = 11.0  # Wang1998
D_0_GS = 10.0  # hPa, Leuning 1995
G0P = 0.01  # mol H20 m-2 s-1
REL_DIFF = 0.001
N_ITERATIONS = 100
CANOPY_LAYERS = 10
# Small number to avoid divisions by zero
EPSILON = 1e-9

LEUNING = 0
MEDLYN = 1


def _safe_div(num, den, fill=0.):
    """Element-wise num / den returning ``fill`` where den == 0 or non finite."""
    num, den = np.broadcast_arrays(np.asarray(num, dtype=float),
                                   np.asarray(den, dtype=float))
    out = np.full(num.shape, fill, dtype=float)
    valid = np.logical_and(np.isfinite(den), den != 0)
    np.divide(num, den, out=out, where=valid)
    return out


def _as_float_array(x):
    return np.array(x, dtype=float, ndmin=1)

def gpp_leaf_no_gs(t_a_k,
                   vpd,
                   apar,
                   ca=412.,
                   theta=0.9,
                   alpha=0.2,
                   c_kc=None,
                   c_ko=None,
                   c_tes=None,
                   c_rd=None,
                   c_vcx=None,
                   c_jx=None,
                   c_tpu=None,
                   gs_model=LEUNING,
                   gs_kw=None,
                   fw=1,
                   oi=OI):
    """Model of photosynthesis Dewar+Farquhar.
    The function evaluates assimilation and conductance limited by temperature
    (Bernacchi's or Arrhenius equation) and radiation.

    Parameters
    ----------
    t_a_k : float or array_like
        Air temperature (Kelvin)
    vpd : float or array_like
        Vapor pressure deficit (mb)
    apar : float or array_like
        Absorbed photosynthetical active radiation
    ca : float or array_like
        Air CO2 concentration (micromol mol-1)
    theta : float
        Shape parameter for hyperbola (no units).
        Default 0.9 from [DiazEspejo2006]_
    alpha : float
        Quantum yield (mol electrons / mol quanta).
        Default 0.2 from [DiazEspejo2006]_
    c_kc : tuple
        Reference value at 25 degC  and activation energy (J mol-1) for
        Michaelis constant for CO2 (micromol mol-1).
        Default (404.9, 79430 J mol-1) after [Bonan2011]_
    c_ko : tuple
        Reference value at 25 degC  and activation energy (J mol-1) for
        Michaelis constant for O2 (mmol mol-1).
        Default (278.4, 36380 J mol-1) after [Bonan2011]_
    c_tes : tuple
        Reference value at 25 degC and activation energy (J mol-1) for
        CO2 compensation point in the absence of Rd (micromol mol-1)
        Default (42.75, 37830 J mol-1) after [Bonan2011]_
    c_rd : tuple
        Reference value at 25 degC  and activation energy (J mol-1) for
        respiration (micromol m-2 s-1), optionally followed by deactivation
        energy (J mol-1) and entropy term (J mol-1 K-1).
        Default (0.015 * Vcmax25, 46390, 150650, 490) after [Bonan2011]_
    c_vcx : tuple
        Reference value at 25 degC  and activation energy (J mol-1) for
        maximum catalytic activity of Rubisco in the presence of saturating
        amounts of RuBP and CO2 (micromol m-2 s-1), optionally followed by
        deactivation energy (J mol-1) and entropy term (J mol-1 K-1).
        Default (84.2, 65330, 149250, 485) after [Bonan2011]_
    c_jx : tuple
        Reference value at 25 degC  and activation energy (J mol-1) for
        maximum rate of electron transport at saturating irradiance (micromol m-2 s-1),
        optionally followed by deactivation energy (J mol-1) and entropy term.
        Default (1.97 * Vcmax25, 43540, 152040, 495) after [Bonan2011]_
    c_tpu : tuple, optional
        Temperature response parameters for Triose phosphate utilization.
        Default after [Bonan2011]_
    gs_model : int
        Stomatal conductance model to use: 0: LEUNING; 1: MEDLYN
    gs_kw : dict, optional
        Stomatal conductance parameters.
        if gs_model ==  LEUNING: gs_kw={"g0p" , "a_1", "d_0"}
        elif gs_model ==  MEDLYN: gs_kw={"g0p" , "g_1"}
        Default {"g0p": G0P, "a_1": A_GS, "d_0": D_0_GS}
    fw : float or array_like, optional
        Stress reduction factor of stomata conductance, default=1 (no stress)
    oi : float or array_like, optional
        intercellular O2 mol fraction, default 210 mmol mol-1

    Returns
    -------
    gpp : float or array_like
        Gross Primary Production (micromol C02 m-2 s-1)
    rd : float or array_like
        Leaf respiration (micromol C02 m-2 s-1)
    gs :  float or array_like
        Leaf Stomata conductance to CO2 (mol CO2 m-2 s-1)
    ci : float or array_like
        Leaf substomatal C02 concentration (micromol mol-1)
    temp_limited : bool or array_like
        Flag for cases with photosynthesis limited by temperature

    References
    ----------
    .. [Leuning_1995] Leuning. A critical appraisal of a combined stomatal-
        photosynthesis model for C3 plants.
        Plant, Cell and Environment (1995) 18, 339-355
        https://doi.org/10.1111/j.1365-3040.1995.tb00370.x
    .. [Bernacchi2001] Bernacchi, C.J., Singsaas, E.L., Pimentel, C., Portis Jr,
        A.R. and Long, S.P., 2001.
        Improved temperature response functions for models of Rubisco-limited
        photosynthesis.
        Plant, Cell & Environment, 24(2), pp.253-259.
        https://doi.org/10.1111/j.1365-3040.2001.00668.x
    .. [DiazEspejo2006] Diaz-Espejo, A., Walcroft, A.S., Fernandez, J.E.,
        Hafidi, B., Palomo, M.J. and Giron, I.F., 2006.
        Modeling photosynthesis in olive leaves under drought conditions.
        Tree Physiology, 26(11), pp.1445-1456.
        https://doi.org/10.1093/treephys/26.11.1445
    .. [Medlyn2002] Medlyn, B.E., Dreyer, E., Ellsworth, D., Forstreuter,
        M., Harley, P.C., Kirschbaum, M.U.F., Le Roux, X., Montpied, P.,
        Strassemeyer, J., Walcroft, A. and Wang, K., 2002.
        Temperature response of parameters of a biochemically based model of
        photosynthesis. II. A review of experimental data.
        Plant, Cell & Environment, 25(9), pp.1167-1179.
        https://doi.org/10.1046/j.1365-3040.2002.00891.
    """
    if gs_kw is None:
        gs_kw = {"g0p": G0P, "a_1": A_GS, "d_0": D_0_GS}
    t_a_k = _as_float_array(t_a_k)
    [vpd, apar, ca, fw] = map(_check_default_parameter_size,
                              [vpd, apar, ca, fw],
                              4 * [t_a_k])
    gs_kw = {k: _check_default_parameter_size(v, t_a_k)
             for k, v in gs_kw.items()}

    vc_max, j_max, rd, kc, ko, tes_star, tpu = get_photosynthesis_params(t_a_k,
                                                                         c_kc=c_kc,
                                                                         c_ko=c_ko,
                                                                         c_tes=c_tes,
                                                                         c_rd=c_rd,
                                                                         c_vcx=c_vcx,
                                                                         c_jx=c_jx,
                                                                         c_tpu=c_tpu)

    # calculate electron flux by solving the non-rectangular hyperbolic function:
    # (Eq. A3 [Leuning_1995]_)
    j_i = electron_transport_rate(apar, j_max, alpha=alpha, theta=theta)

    assim, gst, ci, temp_limited = gs_solver_leaf(vpd,
                                                 ca,
                                                 vc_max,
                                                 kc,
                                                 ko,
                                                 j_i,
                                                 tes_star,
                                                 rd,
                                                 gs_model,
                                                 gs_kw,
                                                 oi=oi,
                                                 fw=fw)

    gpp = assim + rd
    return gpp, rd, gst, ci, temp_limited


def gs_solver_leaf(vpd,
                   ca,
                   vc_max,
                   kc,
                   ko,
                   j_i,
                   tes_star,
                   rd,
                   gs_model,
                   gs_kw,
                   oi=OI,
                   fw=1):
    """Function to compute net assimilation and photosynthesis at potential
    values,i.e. without taking into account the stomatal conductance reduction
    associated with the leaf water potential

    Parameters
    ----------
    vpd : float or array_like
        Vapor pressure deficit (mb)
    ca : float or array_like
        Air CO2 concentration (micromol mol-1)
    vc_max : float or array_like
        Maximum catalytic activity of Rubisco in the presence of saturating
        levels of RuP^ and CO2 (micromol m-2 s-1)
    kc : float or array_like
        Michaelis constant for CO2 (no units)
    ko : float or array_like
        Michaelis constant for O2 (no units)
    j_i : float or array_like
        Electron transport rate for a given absorbed photon irradiance (micromol m-2 s-1)
    tes_star : float or array_like
        CO2 compensation point in the absence of dark respiration (micromol mol-1)
    rd : float or array_like
        Mitocondrial respiration (micromol m-2 s-1)
    gs_model : int
        Stomatal conductance model to use: 0: LEUNING; 1: MEDLYN
    gs_kw : dict
        Stomatal conductance parameters (arrays of the same shape as vpd).
        if gs_model ==  LEUNING: gs_kw={"g0p" , "a_1", "d_0"}
        elif gs_model ==  MEDLYN: gs_kw={"g0p" , "g_1"}
        g0p is the minimum H2O conductance (mol m-2 s-1)
    oi : float
        intercellular O2 mol fraction (mmol mol-1)
    fw : array_like
        Stress reduction factor of stomata conductance

    Returns
    -------
    assim : float or array_like
        Net Assimilation rate (micromol m-2 s-1)
    gs : float or array_like
        CO2 Stomatal conductance (mol C02 m-2 s-1)
    ci : float or array_like
        Leaf substomatal C02 concentration (micromol mol-1)
    temp_limited : bool or array_like
        Flag for cases with photosynthesis limited by Rubisco activity

    References
    ----------
    .. [Leuning_1995] Leuning. A critical appraisal of a combined stomatal-
        photosynthesis model for C3 plants.
        Plant, Cell and Environment (1995) 18, 339-355
        https://doi.org/10.1111/j.1365-3040.1995.tb00370.x
    """
    # Avoid side effects on the caller's dictionary
    gs_kw = gs_kw.copy()
    fw = _check_default_parameter_size(fw, vpd)
    # Initiate with ci = ca
    ci = np.array(np.broadcast_to(ca, vpd.shape), dtype=float)
    # First guess of canopy assimilation and canopy cod
    assim, temp_limited = calc_assim(ci, vc_max, kc, ko, j_i, tes_star, rd, oi=oi)
    if gs_model == LEUNING:
        model = gs_ball_berry_leuning
        gs_kw["tes"] = compensation_point(
            tes_star, vc_max, rd, kc, ko, oi=oi)
    elif gs_model == MEDLYN:
        model = gs_optimal_medlyn
    else:
        raise ValueError(f"Unknown gs_model {gs_model}")
    gst = model(assim, ca, vpd, fw=fw, **gs_kw)
    gst = np.maximum(gst, gs_kw["g0p"])
    # Convert H2O conductance to CO2
    gst /= GV_GC_RATIO
    assim_old = assim.copy()
    gst_old = gst.copy()
    ci_old = ci.copy()
    i = np.ones(vpd.shape, dtype=bool)
    n_iterations = 0
    while np.any(i) and n_iterations < N_ITERATIONS:
        assim[i], temp_limited[i] = calc_assim(ci[i], vc_max[i], kc[i], ko[i], j_i[i],
                                               tes_star[i], rd[i], oi=oi)
        gs_kw_reduced = {k: v[i] for k, v in gs_kw.items()}
        gst[i] = model(
            assim[i], ca[i], vpd[i], fw=fw[i], **gs_kw_reduced)

        gst[i] = np.maximum(gst[i], gs_kw["g0p"][i])
        # Convert H2O conductance to CO2
        gst[i] /= GV_GC_RATIO
        ci[i] = ca[i] - assim[i] / gst[i]
        a_diff = np.abs((assim - assim_old) / assim_old)
        gst_diff = np.abs((gst - gst_old) / gst_old)
        ci_diff = np.abs((ci - ci_old) / ci_old)
        i = np.logical_or.reduce((a_diff > REL_DIFF,
                                  gst_diff > REL_DIFF,
                                  ci_diff > REL_DIFF))
        assim_old = assim.copy()
        gst_old = gst.copy()
        ci_old = ci.copy()
        n_iterations += 1
        logger.debug(
            f"Iteration: {n_iterations}, non-converged pixels: {np.sum(i)}, "
            f"max A diff: {np.nanmax(a_diff):4.3f}, "
            f"max Gs diff: {np.nanmax(gst_diff):4.3f}, "
            f"max Ci diff: {np.nanmax(ci_diff):4.3f}")

    if np.any(i):
        logger.warning(f"gs_solver_leaf did not converge for {np.sum(i)} "
                       f"elements after {N_ITERATIONS} iterations")
    return assim, gst, ci, temp_limited


def gpp_canopy_no_gs(vpd,
                     r_x,
                     r_a,
                     t_a_k,
                     lai,
                     par_dir,
                     par_dif,
                     sza,
                     lai_eff=None,
                     x_lad=1,
                     rho_leaf=0.05,
                     tau_leaf=0.05,
                     rho_soil=0.15,
                     press=1013.15,
                     ca=412.,
                     theta=0.9,
                     alpha=0.2,
                     c_kc=None,
                     c_ko=None,
                     c_tes=None,
                     c_rd=None,
                     c_vcx=None,
                     c_jx=None,
                     c_tpu=None,
                     oi=OI,
                     f_soil=0,
                     kn=0.11,
                     kd_star=1e-6,
                     gs_model=LEUNING,
                     gs_kw=None,
                     fw=1,
                     leaf_type=1):
    """Two big-leaf model of photosynthesis Dewar+Farquhar coupled with
    a stomatal conductance model.
    The function evaluates assimilation and conductance limited by temperature
    (Bernacchi's or Arrhenius equation) and radiation.

    Parameters
    ----------
    vpd : float or array_like
        Vapor pressure deficit (mb)
    r_x : float or array_like
        Boundary canopy resistance to heat transport (s m-1)
    r_a : float or array_like
       Aerodynamic resistance to heat transport (s m-1)
    t_a_k : float or array_like
        Air temperature (Kelvin)
    lai : float or array_like
        Leaf Area Index
    par_dir : float or array_like
        PAR beam irradiance at the top of the canopy (micromol m-2 s-1)
    par_dif : float or array_like
        PAR diffuse irradiance at the top of the canopy (micromol m-2 s-1)
    sza : float or array_like
        Sun Zenith Angle (degrees)
    lai_eff : float or array_like, optional
        Effective Leaf Area Index for beam radiation for a clumped canopy.
        Set None (default) for a horizontally homogenous canopy.
    x_lad : float or array_like, optional
        Chi parameter for the ellipsoidal Leaf Angle Distribution function,
        use x_LAD=1 for a spherical LAD.
    rho_leaf : float, or array_like
        Leaf bihemispherical reflectance
    tau_leaf : float, or array_like
        Leaf bihemispherical transmittance
    rho_soil : float
        Soil bihemispherical reflectance
    press : float or array_like, optional
        Surface atmospheric pressure (mb), default = 1013.15 mb
    ca : float or array_like, optional
        Air CO2 concentration (micromol mol-1), default = 412 micromol mol-1
    theta : float, optional
        Shape parameter for hyperbola (no units).
        Default 0.9 from [DiazEspejo2006]_
    alpha : float, optional
        Quantum yield (mol electrons / mol quanta).
        Default 0.2 from [DiazEspejo2006]_
    c_kc : tuple, optional
        Reference value at 25 degC  and activation energy (J mol-1) for
        Michaelis constant for CO2 (micromol mol-1).
        Default (404.9, 79430 J mol-1) after [Bonan2011]_
    c_ko : tuple, optional
        Reference value at 25 degC  and activation energy (J mol-1) for
        Michaelis constant for O2 (mmol mol-1).
        Default (278.4, 36380 J mol-1) after [Bonan2011]_
    c_tes : tuple, optional
        Reference value at 25 degC and activation energy (J mol-1) for
        CO2 compensation point in the absence of Rd (micromol mol-1)
        Default (42.75, 37830 J mol-1) after [Bonan2011]_
    c_rd : tuple, optional
        Reference value at 25 degC  and activation energy (J mol-1) for
        respiration (micromol m-2 s-1), optionally followed by deactivation
        energy (J mol-1) and entropy term (J mol-1 K-1).
        Default (0.015 * Vcmax25, 46390, 150650, 490) after [Bonan2011]_
    c_vcx : tuple, optional
        Reference value at 25 degC  and activation energy (J mol-1) for
        maximum catalytic activity of Rubisco in the presence of saturating
        amounts of RuBP and CO2 (micromol m-2 s-1), optionally followed by
        deactivation energy (J mol-1) and entropy term (J mol-1 K-1).
        Default (84.2, 65330, 149250, 485) after [Bonan2011]_
    c_jx : tuple, optional
        Reference value at 25 degC  and activation energy (J mol-1) for
        maximum rate of electron transport at saturating irradiance (micromol m-2 s-1),
        optionally followed by deactivation energy (J mol-1) and entropy term.
        Default (1.97 * Vcmax25, 43540, 152040, 495) after [Bonan2011]_
    oi : float or array_like, optional
        intercellular O2 mol fraction, default 210 mmol mol-1
    kn : float or array_like, optional
        Nitrogen decay coefficient through the canopy.
        Set to None for assuming homogeneous N distribution (e.g. short canopies)
        default = 0.11 after [Bonan2011]_
    f_soil : float or array_like, optional
        Soil Respiration (micromol m-2 s-1), default = 0 (micromol m-2 s-1).
    kd_star : float, optional
        Decay coefficient of Jmax through the canopy
    gs_model : int
        Stomatal conductance model to use: 0: LEUNING; 1: MEDLYN
    gs_kw : dict, optional
        Stomatal conductance parameters.
        if gs_model ==  LEUNING: gs_kw={"g0p" , "a_1", "d_0"}
        elif gs_model ==  MEDLYN: gs_kw={"g0p" , "g_1"}
        Default {"g0p": G0P, "a_1": A_GS, "d_0": D_0_GS}
    fw : float or array_like, optional
        Stress reduction factor of stomata conductance, default=1 (no stress)
    leaf_type : int or array_like
        1: Hypostomatous leaves (stomata only in one side of the leaf)
        2: Amphistomatous leaves (stomata in both sides of the leaf)

    Returns
    -------
    gpp : float or array_like
        Gross Primary Production (micromol C02 m-2 s-1)
    rd : float or array_like
        Canopy respiration (micromol C02 m-2 s-1)
    gs :  float or array_like
        Effective leaf Stomata conductance to CO2 (mol C02 m-2 s-1)
    ci : float or array_like
        Effective leaf substomatal C02 concentration (micromol mol-1)
    temp_limited : float or array_like
        Fraction of the canopy (sunlit/shaded weighted) with photosynthesis
        limited by Rubisco activity

    References
    ----------
    .. [Wang1998] Wang, Y.-P., Leuning, R., 1998.
        A two-leaf model for canopy conductance, photosynthesis and partitioning
        of available energy I:
        Agricultural and Forest Meteorology 91, 89-111.
        https://doi.org/10.1016/S0168-1923(98)00061-6
    .. [Tuzet2003] Tuzet, A., Perrier, A., Leuning, R., 2003.
        A coupled model of stomatal conductance, photosynthesis and transpiration.
        Plant, Cell & Environment 26, 1097-1116.
        https://doi.org/10.1046/j.1365-3040.2003.01035.x
    .. [Bonan2011] Bonan, G.B., Lawrence, P.J., Oleson, K.W., Levis, S., Jung, M.,
        Reichstein, M., Lawrence, D.M., Swenson, S.C., 2011.
        Improving canopy processes in the Community Land Model version 4 (CLM4)
        using global flux fields empirically inferred from FLUXNET data.
        J. Geophys. Res. 116, G02014.
        https://doi.org/10.1029/2010JG001593
    .. [Leuning_1995] Leuning. A critical appraisal of a combined stomatal-
        photosynthesis model for C3 plants.
        Plant, Cell and Environment (1995) 18, 339-355
        https://doi.org/10.1111/j.1365-3040.1995.tb00370.x
    .. [Bernacchi2001] Bernacchi, C.J., Singsaas, E.L., Pimentel, C., Portis Jr,
        A.R. and Long, S.P., 2001.
        Improved temperature response functions for models of Rubisco-limited
        photosynthesis.
        Plant, Cell & Environment, 24(2), pp.253-259.
        https://doi.org/10.1111/j.1365-3040.2001.00668.x

    """

    if gs_kw is None:
        gs_kw = {"g0p": G0P, "a_1": A_GS, "d_0": D_0_GS}
    vpd = _as_float_array(vpd)
    if lai_eff is None:
        lai_eff = lai
    [r_x, r_a, t_a_k, lai, lai_eff, par_dir, par_dif, sza, rho_leaf, tau_leaf,
     rho_soil, press, ca, f_soil, fw] = map(
        _check_default_parameter_size,
        [r_x, r_a, t_a_k, lai, lai_eff, par_dir, par_dif, sza, rho_leaf,
         tau_leaf, rho_soil, press, ca, f_soil, fw],
        15 * [vpd])
    gs_kw = {k: _check_default_parameter_size(v, t_a_k)
             for k, v in gs_kw.items()}
    # parameters of Farquar are calculated using functions of temperature
    vc_max, j_max, rd, kc, ko, tes_star, tpu = get_photosynthesis_params(t_a_k,
                                                                         c_kc=c_kc,
                                                                         c_ko=c_ko,
                                                                         c_tes=c_tes,
                                                                         c_rd=c_rd,
                                                                         c_vcx=c_vcx,
                                                                         c_jx=c_jx,
                                                                         c_tpu=c_tpu)

    ############################################################################
    # Integrate Photosyntesis variables based on [Wang1998]_
    ############################################################################
    # Beam extinction coefficient
    kb = rad.calc_K_be_Campbell(sza, x_lad)
    # Sunlint and shaded leaves
    lai_sunlit = canopy_integral(lai_eff, kb)  # Eq. 3 in [Dai2004]_
    lai_sunlit[~np.isfinite(lai_sunlit)] = 0.
    lai_sunlit = np.maximum(lai_sunlit, 0.)
    lai_sunlit = np.minimum(lai_sunlit, lai)
    lai_shaded = lai - lai_sunlit  # Eq. 3 in [Dai2004]_
    w_sunlit = _safe_div(lai_sunlit, lai)  # Eq. 4 in [Dai2004]_
    w_shaded = np.where(lai > 0, 1. - w_sunlit, 0.)  # Eq. 4 in [Dai2004]_

    # Scaling up the parameters from single leaf to the big leaves
    # Eq. A11 in [Tuzet2013]_
    if not kn:
        kn = 1e-6

    # Canopy integral for V_max and Rd
    canopy_decay = canopy_integral(lai, kn)
    canopy_decay_sunlit = canopy_integral(lai_eff, kn + kb)
    canopy_decay_sunlit[np.isnan(canopy_decay_sunlit)] = 0
    canopy_decay_shaded = canopy_decay - canopy_decay_sunlit
    canopy_decay_shaded[np.isnan(canopy_decay_shaded)] = 0
    vc_max_sunlit = vc_max * canopy_decay_sunlit
    vc_max_shaded = vc_max * canopy_decay_shaded
    rd_sunlit = rd * canopy_decay_sunlit
    rd_shaded = rd * canopy_decay_shaded
    # Canopy spectral coefficients
    albb, albd, taubt, taudt = rad.calc_spectra_Cambpell(lai,
                                                         sza,
                                                         rho_leaf,
                                                         tau_leaf,
                                                         rho_soil,
                                                         x_lad=x_lad,
                                                         lai_eff=lai_eff)

    # Canopy integral for Jc
    canopy_decay_sunlit = canopy_integral(lai_eff, kd_star + kb)
    canopy_decay_sunlit[np.isnan(canopy_decay_sunlit)] = 0
    canopy_decay_shaded = canopy_integral(lai, kd_star) - canopy_decay_sunlit
    canopy_decay_shaded[np.isnan(canopy_decay_shaded)] = 0
    jc_max_sunlit = j_max * canopy_decay_sunlit
    jc_max_shaded = j_max * canopy_decay_shaded

    # calculate electron flux by solving the non-rectangular hyperbolic function:
    # (Eq. A3 [Leuning_1995]_)
    apar_sunlit = (1.0 - taubt) * (1.0 - albb) * par_dir + \
                  w_sunlit * (1.0 - taudt) * (1.0 - albd) * par_dif
    j_sunlit = electron_transport_rate(apar_sunlit, jc_max_sunlit, alpha=alpha, theta=theta)
    # calculate electron flux by solving the non-rectangular hyperbolic function:
    # (Eq. A3 [Leuning_1995]_)
    apar_shaded = w_shaded * (1.0 - taudt) * (1.0 - albd) * par_dif
    j_shaded = electron_transport_rate(apar_shaded, jc_max_shaded, alpha=alpha, theta=theta)

    # Convert heat resistances to CO2 transport
    r_x = (2. / leaf_type) * res.molm2s1_2_ms1(t_a_k, press) * r_x * GV_GC_RATIO_CONV
    r_a = res.molm2s1_2_ms1(t_a_k, press) * r_a
    # Canopy resistance to CO2 trasnport corresponds to
    # the canopy stomatal and boundary layer resistances in series
    # Each big leaf gets its share (w) of the canopy boundary-layer and
    # aerodynamic conductances and of the soil CO2 flux, so that soil
    # respiration is not counted twice
    assim_shaded, gs_shaded, ci_shaded, temp_limited_shaded = gs_solver_canopy(vpd,
                                                                               lai_shaded,
                                                                               _safe_div(r_x, w_shaded, np.inf),
                                                                               _safe_div(r_a, w_shaded, np.inf),
                                                                               ca,
                                                                               vc_max_shaded,
                                                                               kc,
                                                                               ko,
                                                                               j_shaded,
                                                                               tes_star,
                                                                               rd_shaded,
                                                                               f_soil * w_shaded,
                                                                               gs_model,
                                                                               gs_kw,
                                                                               oi=oi,
                                                                               fw=fw,
                                                                               leaf_type=leaf_type)

    assim_sunlit, gs_sunlit, ci_sunlit, temp_limited_sunlit = gs_solver_canopy(vpd,
                                                                               lai_sunlit,
                                                                               _safe_div(r_x, w_sunlit, np.inf),
                                                                               _safe_div(r_a, w_sunlit, np.inf),
                                                                               ca,
                                                                               vc_max_sunlit,
                                                                               kc,
                                                                               ko,
                                                                               j_sunlit,
                                                                               tes_star,
                                                                               rd_sunlit,
                                                                               f_soil * w_sunlit,
                                                                               gs_model,
                                                                               gs_kw,
                                                                               oi=oi,
                                                                               fw=fw,
                                                                               leaf_type=leaf_type)

    # Big leaves without leaf area do not contribute
    sunlit, shaded = w_sunlit > 0, w_shaded > 0
    assim = np.where(shaded, assim_shaded, 0.) + np.where(sunlit, assim_sunlit, 0.)
    rd = rd_shaded + rd_sunlit
    gs = (np.where(shaded, w_shaded * gs_shaded, 0.)
          + np.where(sunlit, w_sunlit * gs_sunlit, 0.))
    ci = (np.where(shaded, w_shaded * ci_shaded, 0.)
          + np.where(sunlit, w_sunlit * ci_sunlit, 0.))
    temp_limited = (np.where(shaded, w_shaded * temp_limited_shaded, 0.)
                    + np.where(sunlit, w_sunlit * temp_limited_sunlit, 0.))

    gpp = assim + rd
    return gpp, rd, gs, ci, temp_limited


def gs_solver_canopy(vpd,
                     lai,
                     r_x,
                     r_a,
                     ca,
                     vc_max,
                     kc,
                     ko,
                     j_c,
                     tes_star,
                     rd,
                     f_soil,
                     gs_model,
                     gs_kw,
                     oi=OI,
                     fw=1,
                     leaf_type=1):
    """Iterative solution of a coupled canopy stomatal conductance and
    photosynthesis model, with CO2 transport through the boundary layer,
    the aerodynamic resistance and soil respiration [Tuzet2003]_.

    Parameters
    ----------
    vpd : array_like
        Vapor pressure deficit (mb)
    lai : array_like
        Leaf Area Index of the (big) leaf
    r_x : array_like
        Boundary layer resistance to CO2 (m2 s mol-1)
    r_a : array_like
        Aerodynamic resistance to CO2 (m2 s mol-1)
    ca : array_like
        Air CO2 concentration (micromol mol-1)
    vc_max : array_like
        Canopy-integrated Vcmax (micromol m-2 s-1)
    kc : array_like
        Michaelis constant for CO2 (micromol mol-1)
    ko : array_like
        Michaelis constant for O2 (mmol mol-1)
    j_c : array_like
        Canopy-integrated electron transport rate (micromol m-2 s-1)
    tes_star : array_like
        CO2 compensation point in the absence of dark respiration (micromol mol-1)
    rd : array_like
        Canopy-integrated respiration (micromol m-2 s-1)
    f_soil : array_like
        Soil respiration (micromol m-2 s-1)
    gs_model : int
        Stomatal conductance model to use: 0: LEUNING; 1: MEDLYN
    gs_kw : dict
        Stomatal conductance parameters at leaf level, g0p being the minimum
        leaf H2O conductance (mol m-2 s-1)
    oi : float
        intercellular O2 mol fraction (mmol mol-1)
    fw : float or array_like
        Stress reduction factor of stomata conductance
    leaf_type : int or array_like
        1: Hypostomatous leaves (stomata only in one side of the leaf)
        2: Amphistomatous leaves (stomata in both sides of the leaf)

    Returns
    -------
    assim : array_like
        Canopy net assimilation (micromol m-2 s-1)
    gst : array_like
        Effective leaf stomatal conductance to CO2 (mol m-2 s-1)
    ci : array_like
        Substomatal CO2 concentration (micromol mol-1)
    temp_limited : array_like
        Flag for cases with photosynthesis limited by Rubisco activity
    """
    gs_kw = gs_kw.copy()
    fw = _check_default_parameter_size(fw, vpd)
    # Canopy minimum conductance
    g0_c = np.maximum(lai * gs_kw.pop("g0p") * leaf_type, EPSILON)
    # Initiate with ci = ca
    ci = np.array(np.broadcast_to(ca, vpd.shape), dtype=float)
    if gs_model == LEUNING:
        model = gs_ball_berry_leuning
        gs_kw["tes"] = compensation_point(tes_star, vc_max, rd, kc, ko, oi=oi)
    elif gs_model == MEDLYN:
        model = gs_optimal_medlyn
    else:
        raise ValueError(f"Unknown gs_model {gs_model}")
    # First guess of canopy assimilation and canopy cod
    assim, temp_limited = calc_assim(ci, vc_max, kc, ko, j_c, tes_star, rd, oi=oi)
    gs = model(assim, ca, vpd, g0p=g0_c, fw=fw, **gs_kw)
    gs = np.maximum(gs, g0_c)
    # Convert H2O conductance to CO2
    gs /= GV_GC_RATIO
    assim_old = assim.copy()
    gs_old = gs.copy()
    ci_old = ci.copy()
    i = np.ones(vpd.shape, dtype=bool)
    n_iterations = 0
    while np.any(i) and n_iterations < N_ITERATIONS:
        r_c = r_x[i] + 1. / gs[i]
        assim[i], ci[i], temp_limited[i] = assim_tuzet(r_c, r_a[i], ca[i], vc_max[i],
                                                       kc[i], ko[i], j_c[i], tes_star[i],
                                                       rd[i], f_soil[i], oi=oi)
        cv = calc_cv(ci[i], ca[i], r_c, r_a[i], f_soil[i])
        gs_kw_reduced = {k: v[i] for k, v in gs_kw.items()}
        gs[i] = model(
            assim[i], cv, vpd[i], g0p=g0_c[i], fw=fw[i], **gs_kw_reduced)

        gs[i] = np.maximum(gs[i], g0_c[i])
        # Convert H2O conductance to CO2
        gs[i] /= GV_GC_RATIO
        a_diff = np.abs((assim - assim_old) / assim_old)
        gs_diff = np.abs((gs - gs_old) / gs_old)
        ci_diff = np.abs((ci - ci_old) / ci_old)
        i = np.logical_or.reduce((a_diff > REL_DIFF,
                                  gs_diff > REL_DIFF,
                                  ci_diff > REL_DIFF))
        assim_old = assim.copy()
        gs_old = gs.copy()
        ci_old = ci.copy()
        n_iterations += 1
        logger.debug(f"Iteration: {n_iterations}, non-converged pixels: {np.sum(i)}, "
              f"max A diff: {np.nanmax(a_diff):4.3f}, "
              f"max Gs diff: {np.nanmax(gs_diff):4.3f}, "
              f"max Ci diff: {np.nanmax(ci_diff):4.3f}")

    if np.any(i):
        logger.warning(f"gs_solver_canopy did not converge for {np.sum(i)} "
                       f"elements after {N_ITERATIONS} iterations")
    # Compute effective leaf stomata conductance
    gst = _safe_div(gs, lai * leaf_type, np.nan)
    return assim, gst, ci, temp_limited


def gpp_canopy(gs,
               r_x,
               r_a,
               t_c_k,
               t_a_k,
               lai,
               par_dir,
               par_dif,
               sza,
               lai_eff=None,
               x_lad=1,
               rho_leaf=0.05,
               tau_leaf=0.05,
               rho_soil=0.15,
               press=1013.15,
               ca=412.,
               theta=0.9,
               alpha=0.2,
               c_kc=None,
               c_ko=None,
               c_tes=None,
               c_rd=None,
               c_vcx=None,
               c_jx=None,
               c_tpu=None,
               oi=OI,
               f_soil=0,
               kn=0.11,
               kd_star=1e-6,
               leaf_type=1):
    """Model of photosynthesis Dewar+Farquhar.
    The function evaluates assimilation and conductance limited by temperature
    (Bernacchi's or Arrhenius equation) and radiation.

    Parameters
    ----------
    gs : float or array_like
        C02 Canopy stomatal conductance (mol m-2 s-1)
    r_x : float or array_like
        Boundary canopy resistance to heat transport (s m-1)
    r_a : float or array_like
       Aerodynamic resistance to heat transport (s m-1)
    t_c_k : float or array_like
        Leaf effective temperature (Kelvin)
    t_a_k : float or array_like
        Air temperature (Kelvin)
    lai : float or array_like
        Leaf Area Index
    par_dir : float or array_like
        PAR beam irradiance at the top of the canopy (micromol m-2 s-1)
    par_dif : float or array_like
        PAR diffuse irradiance at the top of the canopy (micromol m-2 s-1)
    sza : float or array_like
        Sun Zenith Angle (degrees)
    lai_eff : float or array_like, optional
        Effective Leaf Area Index for beam radiation for a clumped canopy.
        Set None (default) for a horizontally homogenous canopy.
    x_lad : float or array_like, optional
        Chi parameter for the ellipsoidal Leaf Angle Distribution function,
        use x_LAD=1 for a spherical LAD.
    rho_leaf : float, or array_like
        Leaf bihemispherical reflectance
    tau_leaf : float, or array_like
        Leaf bihemispherical transmittance
    rho_soil : float
        Soil bihemispherical reflectance
    press : float or array_like, optional
        Surface atmospheric pressure (mb), default = 1013.15 mb
    ca : float or array_like, optional
        Air CO2 concentration (micromol mol-1), default = 412 micromol mol-1
    theta : float, optional
        Shape parameter for hyperbola (no units).
        Default 0.9 from [DiazEspejo2006]_
    alpha : float, optional
        Quantum yield (mol electrons / mol quanta).
        Default 0.2 from [DiazEspejo2006]_
    c_kc : tuple, optional
        Reference value at 25 degC  and activation energy (J mol-1) for
        Michaelis constant for CO2 (micromol mol-1).
        Default (404.9, 79430 J mol-1) after [Bonan2011]_
    c_ko : tuple, optional
        Reference value at 25 degC  and activation energy (J mol-1) for
        Michaelis constant for O2 (mmol mol-1).
        Default (278.4, 36380 J mol-1) after [Bonan2011]_
    c_tes : tuple, optional
        Reference value at 25 degC and activation energy (J mol-1) for
        CO2 compensation point in the absence of Rd (micromol mol-1)
        Default (42.75, 37830 J mol-1) after [Bonan2011]_
    c_rd : tuple, optional
        Reference value at 25 degC  and activation energy (J mol-1) for
        respiration (micromol m-2 s-1), optionally followed by deactivation
        energy (J mol-1) and entropy term (J mol-1 K-1).
        Default (0.015 * Vcmax25, 46390, 150650, 490) after [Bonan2011]_
    c_vcx : tuple, optional
        Reference value at 25 degC  and activation energy (J mol-1) for
        maximum catalytic activity of Rubisco in the presence of saturating
        amounts of RuBP and CO2 (micromol m-2 s-1), optionally followed by
        deactivation energy (J mol-1) and entropy term (J mol-1 K-1).
        Default (84.2, 65330, 149250, 485) after [Bonan2011]_
    c_jx : tuple, optional
        Reference value at 25 degC  and activation energy (J mol-1) for
        maximum rate of electron transport at saturating irradiance (micromol m-2 s-1),
        optionally followed by deactivation energy (J mol-1) and entropy term.
        Default (1.97 * Vcmax25, 43540, 152040, 495) after [Bonan2011]_
    oi : float or array_like, optional
        intercellular O2 mol fraction, default 210 mmol mol-1
    kn : float or array_like, optional
        Nitrogen decay coefficient through the canopy.
        Set to None for assuming homogeneous N distribution (e.g. short canopies)
        default = 0.11 after [Bonan2011]_
    f_soil : float or array_like, optional
        Soil Respiration (micromol m-2 s-1), default = 0 (micromol m-2 s-1).
    leaf_type : int or array_like
        1: Hypostomatous leaves (stomata only in one side of the leaf)
        2: Amphistomatous leaves (stomata in both sides of the leaf)

    Returns
    -------
    gpp : float or array_like
        Gross Primary Production (micromol C02 m-2 s-1)
    rd : float or array_like
        Canopy respiration (micromol C02 m-2 s-1)
    ci : float or array_like
        Effective leaf substomatal C02 concentration (micromol mol-1)
    temp_limited : bool or array_like
        Flag for cases with photosynthesis limited by Rubisco activity

    References
    ----------
    .. [Wang1998] Wang, Y.-P., Leuning, R., 1998.
        A two-leaf model for canopy conductance, photosynthesis and partitioning
        of available energy I:
        Agricultural and Forest Meteorology 91, 89-111.
        https://doi.org/10.1016/S0168-1923(98)00061-6
    .. [Tuzet2003] Tuzet, A., Perrier, A., Leuning, R., 2003.
        A coupled model of stomatal conductance, photosynthesis and transpiration.
        Plant, Cell & Environment 26, 1097-1116.
        https://doi.org/10.1046/j.1365-3040.2003.01035.x
    .. [Bonan2011] Bonan, G.B., Lawrence, P.J., Oleson, K.W., Levis, S., Jung, M.,
        Reichstein, M., Lawrence, D.M., Swenson, S.C., 2011.
        Improving canopy processes in the Community Land Model version 4 (CLM4)
        using global flux fields empirically inferred from FLUXNET data.
        J. Geophys. Res. 116, G02014.
        https://doi.org/10.1029/2010JG001593
    .. [Leuning_1995] Leuning. A critical appraisal of a combined stomatal-
        photosynthesis model for C3 plants.
        Plant, Cell and Environment (1995) 18, 339-355
        https://doi.org/10.1111/j.1365-3040.1995.tb00370.x
    .. [Bernacchi2001] Bernacchi, C.J., Singsaas, E.L., Pimentel, C., Portis Jr,
        A.R. and Long, S.P., 2001.
        Improved temperature response functions for models of Rubisco-limited
        photosynthesis.
        Plant, Cell & Environment, 24(2), pp.253-259.
        https://doi.org/10.1111/j.1365-3040.2001.00668.x

    """

    gs = _as_float_array(gs)
    if lai_eff is None:
        lai_eff = lai
    [r_x, r_a, t_c_k, t_a_k, lai, lai_eff, par_dir, par_dif, sza, rho_leaf,
     tau_leaf, rho_soil, press, ca, f_soil] = map(
        _check_default_parameter_size,
        [r_x, r_a, t_c_k, t_a_k, lai, lai_eff, par_dir, par_dif, sza, rho_leaf,
         tau_leaf, rho_soil, press, ca, f_soil],
        15 * [gs])

    # parameters of Farquar are calculated using functions of temperature
    vc_max, j_max, rd, kc, ko, tes_star, tpu = get_photosynthesis_params(t_c_k,
                                                                    c_kc=c_kc,
                                                                    c_ko=c_ko,
                                                                    c_tes=c_tes,
                                                                    c_rd=c_rd,
                                                                    c_vcx=c_vcx,
                                                                    c_jx=c_jx,
                                                                    c_tpu=c_tpu)

    ############################################################################
    # Integrate Photosyntesis variables based on [Wang1998]_
    ############################################################################
    # Beam extinction coefficient
    kb = rad.calc_K_be_Campbell(sza, x_lad)
    # Sunlint and shaded leaves
    lai_sunlit = canopy_integral(lai_eff, kb)  # Eq. 3 in [Dai2004]_
    lai_sunlit[~np.isfinite(lai_sunlit)] = 0.
    lai_sunlit = np.maximum(lai_sunlit, 0.)
    lai_sunlit = np.minimum(lai_sunlit, lai)
    lai_shaded = lai - lai_sunlit  # Eq. 3 in [Dai2004]_
    w_sunlit = _safe_div(lai_sunlit, lai)  # Eq. 4 in [Dai2004]_
    w_shaded = np.where(lai > 0, 1. - w_sunlit, 0.)  # Eq. 4 in [Dai2004]_

    # Scaling up the parameters from single leaf to the big leaves
    # Eq. A11 in [Tuzet2013]_
    if not kn:
        kn = 1e-6

    canopy_decay = canopy_integral(lai, kn)
    rd *= canopy_decay
    tpu *= canopy_decay

    # Canopy integral for V_max
    canopy_decay_sunlit = canopy_integral(lai_eff, kn + kb)
    canopy_decay_sunlit[np.isnan(canopy_decay_sunlit)] = 0
    vc_max_sunlit = vc_max * canopy_decay_sunlit
    canopy_decay_shaded = canopy_decay - canopy_decay_sunlit
    canopy_decay_shaded[np.isnan(canopy_decay_shaded)] = 0
    vc_max_shaded = vc_max * canopy_decay_shaded
    vc_max_c = vc_max_sunlit + vc_max_shaded

    # Canopy spectral coefficients
    albb, albd, taubt, taudt = rad.calc_spectra_Cambpell(lai,
                                                         sza,
                                                         rho_leaf,
                                                         tau_leaf,
                                                         rho_soil,
                                                         x_lad=x_lad,
                                                         lai_eff=lai_eff)

    # Canopy integral for Jc
    canopy_decay_sunlit = canopy_integral(lai_eff, kd_star + kb)
    canopy_decay_sunlit[np.isnan(canopy_decay_sunlit)] = 0
    canopy_decay_shaded = canopy_integral(lai, kd_star) - canopy_decay_sunlit
    canopy_decay_shaded[np.isnan(canopy_decay_shaded)] = 0
    jc_max_sunlit = j_max * canopy_decay_sunlit
    jc_max_shaded = j_max * canopy_decay_shaded

    apar_sunlit = (1.0 - taubt) * (1.0 - albb) * par_dir + \
                  w_sunlit * (1.0 - taudt) * (1.0 - albd) * par_dif

    # calculate electron flux by solving the non-rectangular hyperbolic function:
    # (Eq. A3 [Leuning_1995]_)
    j_sunlit = electron_transport_rate(apar_sunlit, jc_max_sunlit, alpha=alpha, theta=theta)

    apar_shaded = w_shaded * (1.0 - taudt) * (1.0 - albd) * par_dif
    # calculate electron flux by solving the non-rectangular hyperbolic function:
    # (Eq. A3 [Leuning_1995]_)
    j_shaded = electron_transport_rate(apar_shaded, jc_max_shaded, alpha=alpha, theta=theta)
    j_c = j_sunlit + j_shaded

    # Convert heat resistances to CO2 transport
    r_x = (2. / leaf_type) * res.molm2s1_2_ms1(t_a_k, press) * r_x * GV_GC_RATIO_CONV
    r_a = res.molm2s1_2_ms1(t_a_k, press) * r_a
    # Canopy resistance to CO2 trasnport corresponds to
    # the canopy stomatal and boundary layer resistances in series
    r_c = r_x + 1. / gs
    assim, ci, temp_limited = assim_tuzet(r_c, r_a, ca, vc_max_c, kc, ko, j_c,
                                          tes_star, rd, f_soil, tpu=tpu, oi=oi)

    gpp = assim + rd
    return gpp, rd, ci, temp_limited


def gpp_canopy_multilayer(gs,
                          r_x,
                          r_a,
                          t_c_k,
                          t_a_k,
                          lai,
                          par_dir,
                          par_dif,
                          sza,
                          lai_eff=None,
                          x_lad=1,
                          rho_leaf=0.05,
                          tau_leaf=0.05,
                          rho_soil=0.15,
                          press=1013.15,
                          ca=412.,
                          theta=0.9,
                          alpha=0.2,
                          c_kc=None,
                          c_ko=None,
                          c_tes=None,
                          c_rd=None,
                          c_vcx=None,
                          c_jx=None,
                          c_tpu=None,
                          oi=OI,
                          f_soil=0,
                          kn=0.11,
                          kd_star=1e-6,
                          leaf_type=1):
    """Model of photosynthesis Dewar+Farquhar.
    The function evaluates assimilation and conductance limited by temperature
    (Bernacchi's or Arrhenius equation) and radiation.

    Parameters
    ----------
    gs : float or array_like
        C02 Canopy stomatal conductance (mol m-2 s-1)
    r_x : float or array_like
        Boundary canopy resistance to heat transport (s m-1)
    r_a : float or array_like
       Aerodynamic resistance to heat transport (s m-1)
    t_c_k : float or array_like
        Leaf effective temperature (Kelvin)
    t_a_k : float or array_like
        Air temperature (Kelvin)
    lai : float or array_like
        Leaf Area Index
    par_dir : float or array_like
        PAR beam irradiance at the top of the canopy (micromol m-2 s-1)
    par_dif : float or array_like
        PAR diffuse irradiance at the top of the canopy (micromol m-2 s-1)
    sza : float or array_like
        Sun Zenith Angle (degrees)
    lai_eff : float or array_like, optional
        Effective Leaf Area Index for beam radiation for a clumped canopy.
        Set None (default) for a horizontally homogenous canopy.
    x_lad : float or array_like, optional
        Chi parameter for the ellipsoidal Leaf Angle Distribution function,
        use x_LAD=1 for a spherical LAD.
    rho_leaf : float, or array_like
        Leaf bihemispherical reflectance
    tau_leaf : float, or array_like
        Leaf bihemispherical transmittance
    rho_soil : float
        Soil bihemispherical reflectance
    press : float or array_like, optional
        Surface atmospheric pressure (mb), default = 1013.15 mb
    ca : float or array_like, optional
        Air CO2 concentration (micromol mol-1), default = 412 micromol mol-1
    theta : float, optional
        Shape parameter for hyperbola (no units).
        Default 0.9 from [DiazEspejo2006]_
    alpha : float, optional
        Quantum yield (mol electrons / mol quanta).
        Default 0.2 from [DiazEspejo2006]_
    c_kc : tuple, optional
        Reference value at 25 degC  and activation energy (J mol-1) for
        Michaelis constant for CO2 (micromol mol-1).
        Default (404.9, 79430 J mol-1) after [Bonan2011]_
    c_ko : tuple, optional
        Reference value at 25 degC  and activation energy (J mol-1) for
        Michaelis constant for O2 (mmol mol-1).
        Default (278.4, 36380 J mol-1) after [Bonan2011]_
    c_tes : tuple, optional
        Reference value at 25 degC and activation energy (J mol-1) for
        CO2 compensation point in the absence of Rd (micromol mol-1)
        Default (42.75, 37830 J mol-1) after [Bonan2011]_
    c_rd : tuple, optional
        Reference value at 25 degC  and activation energy (J mol-1) for
        respiration (micromol m-2 s-1), optionally followed by deactivation
        energy (J mol-1) and entropy term (J mol-1 K-1).
        Default (0.015 * Vcmax25, 46390, 150650, 490) after [Bonan2011]_
    c_vcx : tuple, optional
        Reference value at 25 degC  and activation energy (J mol-1) for
        maximum catalytic activity of Rubisco in the presence of saturating
        amounts of RuBP and CO2 (micromol m-2 s-1), optionally followed by
        deactivation energy (J mol-1) and entropy term (J mol-1 K-1).
        Default (84.2, 65330, 149250, 485) after [Bonan2011]_
    c_jx : tuple, optional
        Reference value at 25 degC  and activation energy (J mol-1) for
        maximum rate of electron transport at saturating irradiance (micromol m-2 s-1),
        optionally followed by deactivation energy (J mol-1) and entropy term.
        Default (1.97 * Vcmax25, 43540, 152040, 495) after [Bonan2011]_
    oi : float or array_like, optional
        intercellular O2 mol fraction, default 210 mmol mol-1
    kn : float or array_like, optional
        Nitrogen decay coefficient through the canopy.
        Set to None for assuming homogeneous N distribution (e.g. short canopies)
        default = 0.11 after [Bonan2011]_
    f_soil : float or array_like, optional
        Soil Respiration (micromol m-2 s-1), default = 0 (micromol m-2 s-1).
    leaf_type : int or array_like
        1: Hypostomatous leaves (stomata only in one side of the leaf)
        2: Amphistomatous leaves (stomata in both sides of the leaf)

    Returns
    -------
    gpp : float or array_like
        Gross Primary Production (micromol C02 m-2 s-1)
    rd : float or array_like
        Canopy respiration (micromol C02 m-2 s-1)
    ci : float or array_like
        Effective leaf substomatal C02 concentration (micromol mol-1)
    temp_limited : bool or array_like
        Flag for cases with photosynthesis limited by temperature

    References
    ----------
    .. [Dai2004] Dai, Y., Dickinson, R.E., Wang, Y.-P., 2004.
        A Two-Big-Leaf Model for Canopy Temperature, Photosynthesis, and
        Stomatal Conductance.
        J. Climate 17, 2281-2299.
        https://doi.org/10.1175/1520-0442(2004)017<2281:ATMFCT>2.0.CO;2
    .. [Wang1998] Wang, Y.-P., Leuning, R., 1998.
        A two-leaf model for canopy conductance, photosynthesis and partitioning
        of available energy I:
        Agricultural and Forest Meteorology 91, 89-111.
        https://doi.org/10.1016/S0168-1923(98)00061-6
    .. [Tuzet2003] Tuzet, A., Perrier, A., Leuning, R., 2003.
        A coupled model of stomatal conductance, photosynthesis and transpiration.
        Plant, Cell & Environment 26, 1097-1116.
        https://doi.org/10.1046/j.1365-3040.2003.01035.x
    .. [Bonan2011] Bonan, G.B., Lawrence, P.J., Oleson, K.W., Levis, S., Jung, M.,
        Reichstein, M., Lawrence, D.M., Swenson, S.C., 2011.
        Improving canopy processes in the Community Land Model version 4 (CLM4)
        using global flux fields empirically inferred from FLUXNET data.
        J. Geophys. Res. 116, G02014.
        https://doi.org/10.1029/2010JG001593
    .. [Leuning_1995] Leuning. A critical appraisal of a combined stomatal-
        photosynthesis model for C3 plants.
        Plant, Cell and Environment (1995) 18, 339-355
        https://doi.org/10.1111/j.1365-3040.1995.tb00370.x
    .. [Bernacchi2001] Bernacchi, C.J., Singsaas, E.L., Pimentel, C., Portis Jr,
        A.R. and Long, S.P., 2001.
        Improved temperature response functions for models of Rubisco-limited
        photosynthesis.
        Plant, Cell & Environment, 24(2), pp.253-259.
        https://doi.org/10.1111/j.1365-3040.2001.00668.x

    """

    gs = _as_float_array(gs)
    if lai_eff is None:
        lai_eff = lai
    [r_x, r_a, t_c_k, t_a_k, lai, lai_eff, par_dir, par_dif, sza, rho_leaf,
     tau_leaf, rho_soil, press, ca, f_soil] = map(
        _check_default_parameter_size,
        [r_x, r_a, t_c_k, t_a_k, lai, lai_eff, par_dir, par_dif, sza, rho_leaf,
         tau_leaf, rho_soil, press, ca, f_soil],
        15 * [gs])

    # parameters of Farquar are calculated using functions of temperature
    vc_max, j_max, rd, kc, ko, tes_star, tpu = get_photosynthesis_params(t_c_k,
                                                                    c_kc=c_kc,
                                                                    c_ko=c_ko,
                                                                    c_tes=c_tes,
                                                                    c_rd=c_rd,
                                                                    c_vcx=c_vcx,
                                                                    c_jx=c_jx,
                                                                    c_tpu=c_tpu)

    ############################################################################
    # Integrate Photosyntesis variables based on [Wang1998]_
    ############################################################################
    # Beam extinction coefficient
    kb = rad.calc_K_be_Campbell(sza, x_lad)
    sigma_leaf = rho_leaf + tau_leaf  # Leaf scattering coefficient
    abs_leaf_par = 1. - sigma_leaf  # leaf absorbtance

    # Scaling up the parameters from single leaf to the big leaves
    # Eq. A11 in [Tuzet2013]_
    if kn:
        canopy_decay = canopy_integral(lai, kn)
    else:
        canopy_decay = lai.copy()

    rd *= canopy_decay
    vc_max *= canopy_decay
    tpu *= canopy_decay

    # Initialize the integrated canopy electron transport rate variable
    # Top of the canopy electron transport rate
    apar = abs_leaf_par * (kb * par_dir + par_dif)

    # calculate electron flux by solving the non-rectangular hyperbolic function:
    # (Eq. A3 [Leuning_1995]_)
    j_0 = electron_transport_rate(apar, j_max, alpha=alpha, theta=theta)
    j_c = np.zeros(gs.shape)
    delta_lai = lai / CANOPY_LAYERS  # LAI steps through the canopy depth
    for lai_i in np.linspace(lai / CANOPY_LAYERS, lai, CANOPY_LAYERS):
        lai_eff_i = _safe_div(lai_eff * lai_i, lai)
        # PAR transmittance at a given canopy depth
        _, _, taubt, taudt = rad.calc_spectra_Cambpell(lai_i,
                                                       sza,
                                                       rho_leaf,
                                                       tau_leaf,
                                                       rho_soil,
                                                       x_lad=x_lad,
                                                       lai_eff=lai_eff_i)

        # fraction of sunlit and shaded leaf area within the canopy
        w_sunlit = np.exp(-lai_eff_i * kb)  # Eq. C3 in [Wang1998]_
        w_sunlit[np.isnan(w_sunlit)] = 0
        w_shaded = 1. - w_sunlit  # Eq. C4 in [Wang1998]_

        # PAR absorbed by a sunlit leaf at a given canopy depth.
        # Beam PAR per unit sunlit leaf area does not decay with depth (kb * I_b0);
        # the probability of a leaf being sunlit (exp(-kb L)) is in w_sunlit
        apar = abs_leaf_par * kb * par_dir + abs_leaf_par * taudt * par_dif
        apar = np.maximum(0, apar)

        # Decrease J_max according to the canopy profile
        j_max_i = j_max * np.exp(-lai_i * kd_star)
        # calculate electron flux by solving the non-rectangular hyperbolic function:
        # (Eq. A3 [Leuning_1995]_)
        j_sunlit = electron_transport_rate(apar, j_max_i, alpha=alpha, theta=theta)

        # PAR absorbed by a shaded leaf at a given canopy depth
        apar = taudt * abs_leaf_par * par_dif
        apar = np.maximum(0, apar)
        # calculate electron flux by solving the non-rectangular hyperbolic function:
        # (Eq. A3 [Leuning_1995]_)
        j_shaded = electron_transport_rate(apar, j_max_i, alpha=alpha, theta=theta)
        j_1 = w_sunlit * j_sunlit + w_shaded * j_shaded
        # Get the midpoint between the top and bottom of the canopy slice for the numerical integral
        j_i = 0.5 * j_0 + 0.5 * j_1
        # Update the top-layer electron transport rate for the next iteration
        j_0 = j_1.copy()
        # Add the canopy slice electron flux to the canopy integral
        j_c += (j_i * delta_lai)  # Eq. D4 in [Wang1998]_

    # Convert heat resistances to CO2 transport
    r_x = (2. / leaf_type) * res.molm2s1_2_ms1(t_a_k, press) * r_x * GV_GC_RATIO_CONV
    r_a = res.molm2s1_2_ms1(t_a_k, press) * r_a
    # Canopy resistance to CO2 trasnport corresponds to
    # the canopy stomatal and boundary layer resistances in series
    r_c = r_x + 1. / gs
    assim, ci, temp_limited = assim_tuzet(r_c, r_a, ca, vc_max, kc, ko, j_c,
                                          tes_star, rd, f_soil, tpu=tpu, oi=oi)

    gpp = assim + rd
    return gpp, rd, ci, temp_limited


def calc_assim(ci, vc_max, kc, ko, j_i, tes_star, rd, oi=OI):
    """Net assimilation for a given substomatal CO2 concentration.

    Returns
    -------
    assim : float or array_like
        Net assimilation (micromol m-2 s-1)
    temp_limited : bool or array_like
        True where assimilation is limited by Rubisco activity
    """
    bb_t = kc * (1. + oi / ko)
    bb_r = 8. * tes_star
    # Rubisco-limited carboxylation rate (micromol m-2 s-1)
    w_temp = w_func(ci, tes_star, vc_max, bb_t, 1.)
    # RuBP regeneration-limited carboxylation rate (micromol m-2 s-1)
    w_rad = w_func(ci, tes_star, j_i, bb_r, 4.)
    assim = np.minimum(w_temp, w_rad) - rd
    temp_limited = w_temp <= w_rad
    return assim, temp_limited


def gpp_canopy_2leaf(gs,
                     r_x,
                     r_a,
                     t_c_k,
                     t_a_k,
                     lai,
                     par_dir,
                     par_dif,
                     sza,
                     lai_eff=None,
                     x_lad=1,
                     rho_leaf=0.05,
                     tau_leaf=0.05,
                     rho_soil=0.15,
                     press=1013.15,
                     ca=412.,
                     theta=0.9,
                     alpha=0.2,
                     c_kc=None,
                     c_ko=None,
                     c_tes=None,
                     c_rd=None,
                     c_vcx=None,
                     c_jx=None,
                     c_tpu=None,
                     oi=OI,
                     f_soil=0,
                     kn=0.11,
                     kd_star=1e-6,
                     leaf_type=1):
    """Model of photosynthesis Dewar+Farquhar.
    The function evaluates assimilation and conductance limited by temperature
    (Bernacchi's or Arrhenius equation) and radiation.

    Parameters
    ----------
    gs : float or array_like
        C02 Canopy stomatal conductance (mol m-2 s-1)
    r_x : float or array_like
        Boundary canopy resistance to heat transport (s m-1)
    r_a : float or array_like
       Aerodynamic resistance to heat transport (s m-1)
    t_c_k : float or array_like
        Leaf effective temperature (Kelvin)
    t_a_k : float or array_like
        Air temperature (Kelvin)
    lai : float or array_like
        Leaf Area Index
    par_dir : float or array_like
        PAR beam irradiance at the top of the canopy (micromol m-2 s-1)
    par_dif : float or array_like
        PAR diffuse irradiance at the top of the canopy (micromol m-2 s-1)
    sza : float or array_like
        Sun Zenith Angle (degrees)
    lai_eff : float or array_like, optional
        Effective Leaf Area Index for beam radiation for a clumped canopy.
        Set None (default) for a horizontally homogenous canopy.
    x_lad : float or array_like, optional
        Chi parameter for the ellipsoidal Leaf Angle Distribution function,
        use x_LAD=1 for a spherical LAD.
    rho_leaf : float, or array_like
        Leaf bihemispherical reflectance
    tau_leaf : float, or array_like
        Leaf bihemispherical transmittance
    rho_soil : float
        Soil bihemispherical reflectance
    press : float or array_like, optional
        Surface atmospheric pressure (mb), default = 1013.15 mb
    ca : float or array_like, optional
        Air CO2 concentration (micromol mol-1), default = 412 micromol mol-1
    theta : float, optional
        Shape parameter for hyperbola (no units).
        Default 0.9 from [DiazEspejo2006]_
    alpha : float, optional
        Quantum yield (mol electrons / mol quanta).
        Default 0.2 from [DiazEspejo2006]_
    c_kc : tuple, optional
        Reference value at 25 degC  and activation energy (J mol-1) for
        Michaelis constant for CO2 (micromol mol-1).
        Default (404.9, 79430 J mol-1) after [Bonan2011]_
    c_ko : tuple, optional
        Reference value at 25 degC  and activation energy (J mol-1) for
        Michaelis constant for O2 (mmol mol-1).
        Default (278.4, 36380 J mol-1) after [Bonan2011]_
    c_tes : tuple, optional
        Reference value at 25 degC and activation energy (J mol-1) for
        CO2 compensation point in the absence of Rd (micromol mol-1)
        Default (42.75, 37830 J mol-1) after [Bonan2011]_
    c_rd : tuple, optional
        Reference value at 25 degC  and activation energy (J mol-1) for
        respiration (micromol m-2 s-1), optionally followed by deactivation
        energy (J mol-1) and entropy term (J mol-1 K-1).
        Default (0.015 * Vcmax25, 46390, 150650, 490) after [Bonan2011]_
    c_vcx : tuple, optional
        Reference value at 25 degC  and activation energy (J mol-1) for
        maximum catalytic activity of Rubisco in the presence of saturating
        amounts of RuBP and CO2 (micromol m-2 s-1), optionally followed by
        deactivation energy (J mol-1) and entropy term (J mol-1 K-1).
        Default (84.2, 65330, 149250, 485) after [Bonan2011]_
    c_jx : tuple, optional
        Reference value at 25 degC  and activation energy (J mol-1) for
        maximum rate of electron transport at saturating irradiance (micromol m-2 s-1),
        optionally followed by deactivation energy (J mol-1) and entropy term.
        Default (1.97 * Vcmax25, 43540, 152040, 495) after [Bonan2011]_
    oi : float or array_like, optional
        intercellular O2 mol fraction, default 210 mmol mol-1
    kn : float or array_like, optional
        Nitrogen decay coefficient through the canopy.
        default = 0.11 after [Bonan2011]_
    f_soil : float or array_like, optional
        Soil Respiration (micromol m-2 s-1), default = 0 (micromol m-2 s-1).
    leaf_type : int or array_like
        1: Hypostomatous leaves (stomata only in one side of the leaf)
        2: Amphistomatous leaves (stomata in both sides of the leaf)

    Returns
    -------
    gpp : float or array_like
        Gross Primary Production (micromol C02 m-2 s-1)
    rd : float or array_like
        Canopy respiration (micromol C02 m-2 s-1)
    ci : float or array_like
        Effective leaf substomatal C02 concentration (micromol mol-1)
    temp_limited : float or array_like
        Fraction of the canopy (sunlit/shaded weighted) with photosynthesis
        limited by Rubisco activity

    References
    ----------
    .. [Dai2004] Dai, Y., Dickinson, R.E., Wang, Y.-P., 2004.
        A Two-Big-Leaf Model for Canopy Temperature, Photosynthesis, and
        Stomatal Conductance.
        J. Climate 17, 2281-2299.
        https://doi.org/10.1175/1520-0442(2004)017<2281:ATMFCT>2.0.CO;2
    .. [Wang1998] Wang, Y.-P., Leuning, R., 1998.
        A two-leaf model for canopy conductance, photosynthesis and partitioning
        of available energy I:
        Agricultural and Forest Meteorology 91, 89-111.
        https://doi.org/10.1016/S0168-1923(98)00061-6
    .. [Bonan2011] Bonan, G.B., Lawrence, P.J., Oleson, K.W., Levis, S., Jung, M.,
        Reichstein, M., Lawrence, D.M., Swenson, S.C., 2011.
        Improving canopy processes in the Community Land Model version 4 (CLM4)
        using global flux fields empirically inferred from FLUXNET data.
        J. Geophys. Res. 116, G02014.
        https://doi.org/10.1029/2010JG001593
    .. [Leuning_1995] Leuning. A critical appraisal of a combined stomatal-
        photosynthesis model for C3 plants.
        Plant, Cell and Environment (1995) 18, 339-355
        https://doi.org/10.1111/j.1365-3040.1995.tb00370.x
    .. [Bernacchi2001] Bernacchi, C.J., Singsaas, E.L., Pimentel, C., Portis Jr,
        A.R. and Long, S.P., 2001.
        Improved temperature response functions for models of Rubisco-limited
        photosynthesis.
        Plant, Cell & Environment, 24(2), pp.253-259.
        https://doi.org/10.1111/j.1365-3040.2001.00668.x
    """

    gs = _as_float_array(gs)
    if lai_eff is None:
        lai_eff = lai
    [r_x, r_a, t_c_k, t_a_k, lai, lai_eff, par_dir, par_dif, sza, rho_leaf,
     tau_leaf, rho_soil, press, ca, f_soil] = map(
        _check_default_parameter_size,
        [r_x, r_a, t_c_k, t_a_k, lai, lai_eff, par_dir, par_dif, sza, rho_leaf,
         tau_leaf, rho_soil, press, ca, f_soil],
        15 * [gs])

    # parameters of Farquar are calculated using functions of temperature
    vc_max, j_max, rd, kc, ko, tes_star, tpu = get_photosynthesis_params(t_c_k,
                                                                    c_kc=c_kc,
                                                                    c_ko=c_ko,
                                                                    c_tes=c_tes,
                                                                    c_rd=c_rd,
                                                                    c_vcx=c_vcx,
                                                                    c_jx=c_jx,
                                                                    c_tpu=c_tpu)

    ############################################################################
    # Integrate Photosyntesis variables based on [Dai2004]_
    ############################################################################
    # Beam extinction coefficient
    kb = rad.calc_K_be_Campbell(sza, x_lad)
    # Sunlint and shaded leaves
    lai_sunlit = canopy_integral(lai_eff, kb)  # Eq. 3 in [Dai2004]_
    lai_sunlit[np.isnan(lai_sunlit)] = 0.
    lai_sunlit = np.maximum(lai_sunlit, 0.)
    lai_sunlit = np.minimum(lai_sunlit, lai)
    lai_shaded = lai - lai_sunlit  # Eq. 3 in [Dai2004]_
    w_sunlit = _safe_div(lai_sunlit, lai)  # Eq. 4 in [Dai2004]_
    w_shaded = np.where(lai > 0, 1. - w_sunlit, 0.)  # Eq. 4 in [Dai2004]_

    # Scaling up the parameters from single leaf to the big leaves
    # Canopy integral for Vc_max and Respiration
    if not kn:
        kn = 1e-6
    canopy_decay_sunlit = canopy_integral(lai_eff, kn + kb)  # Eq. C6 in [Wang1998]_
    canopy_decay_sunlit[np.isnan(canopy_decay_sunlit)] = 0
    canopy_decay_shaded = canopy_integral(lai, kn) - canopy_decay_sunlit  # Eq. C7 in [Wang1998]_
    canopy_decay_shaded[np.isnan(canopy_decay_shaded)] = 0
    rd_sunlit = rd * canopy_decay_sunlit
    rd_shaded = rd * canopy_decay_shaded
    vc_max_sunlit = vc_max * canopy_decay_sunlit
    vc_max_shaded = vc_max * canopy_decay_shaded
    tpu_sunlit = tpu * canopy_decay_sunlit
    tpu_shaded = tpu * canopy_decay_shaded
    rd = rd_sunlit + rd_shaded

    # Canopy spectral coefficients
    albb, albd, taubt, taudt = rad.calc_spectra_Cambpell(lai,
                                                         sza,
                                                         rho_leaf,
                                                         tau_leaf,
                                                         rho_soil,
                                                         x_lad=x_lad,
                                                         lai_eff=lai_eff)
    # Canopy integral for Jc
    canopy_decay_sunlit = canopy_integral(lai_eff, kd_star + kb)
    canopy_decay_sunlit[np.isnan(canopy_decay_sunlit)] = 0
    canopy_decay_shaded = canopy_integral(lai, kd_star) - canopy_decay_sunlit
    canopy_decay_shaded[np.isnan(canopy_decay_shaded)] = 0
    jc_max_sunlit = j_max * canopy_decay_sunlit
    jc_max_shaded = j_max * canopy_decay_shaded

    apar_sunlit = (1.0 - taubt) * (1.0 - albb) * par_dir + \
                  w_sunlit * (1.0 - taudt) * (1.0 - albd) * par_dif

    # calculate electron flux by solving the non-rectangular hyperbolic function:
    # $\theta J^2  - ( \alpha Q + J_{lmax} ) J + \alpha Q J_{lmax} = 0$
    # (Eq. A3 [Leuning_1995]_)
    j_c_sunlit = electron_transport_rate(apar_sunlit, jc_max_sunlit, alpha=alpha, theta=theta)

    apar_shaded = w_shaded * (1.0 - taudt) * (1.0 - albd) * par_dif
    # calculate electron flux by solving the non-rectangular hyperbolic function:
    # (Eq. A3 [Leuning_1995]_)
    j_c_shaded = electron_transport_rate(apar_shaded, jc_max_shaded, alpha=alpha, theta=theta)

    # Convert heat resistances to CO2 transport
    r_x = (2. / leaf_type) * res.molm2s1_2_ms1(t_a_k, press) * r_x * GV_GC_RATIO_CONV
    r_a = res.molm2s1_2_ms1(t_a_k, press) * r_a
    # Canopy resistance to CO2 trasnport corresponds to
    # the canopy stomatal and boundary layer resistances in series
    r_c = (r_x + 1. / gs)
    # Each big leaf gets its share (w) of the canopy and aerodynamic
    # conductances and of the soil CO2 flux, so that soil respiration is not
    # counted twice
    assim_sunlit, ci_sunlit, temp_limited_sunlit = assim_tuzet(_safe_div(r_c, w_sunlit, np.inf),
                                                               _safe_div(r_a, w_sunlit, np.inf),
                                                               ca,
                                                               vc_max_sunlit,
                                                               kc,
                                                               ko,
                                                               j_c_sunlit,
                                                               tes_star,
                                                               rd_sunlit,
                                                               f_soil * w_sunlit,
                                                               tpu=tpu_sunlit,
                                                               oi=oi)

    assim_shaded, ci_shaded, temp_limited_shaded = assim_tuzet(_safe_div(r_c, w_shaded, np.inf),
                                                               _safe_div(r_a, w_shaded, np.inf),
                                                               ca,
                                                               vc_max_shaded,
                                                               kc,
                                                               ko,
                                                               j_c_shaded,
                                                               tes_star,
                                                               rd_shaded,
                                                               f_soil * w_shaded,
                                                               tpu=tpu_shaded,
                                                               oi=oi)

    # Big leaves without leaf area do not contribute
    sunlit, shaded = w_sunlit > 0, w_shaded > 0
    assim = np.where(shaded, assim_shaded, 0.) + np.where(sunlit, assim_sunlit, 0.)
    ci = (np.where(shaded, w_shaded * ci_shaded, 0.)
          + np.where(sunlit, w_sunlit * ci_sunlit, 0.))
    temp_limited = (np.where(shaded, w_shaded * temp_limited_shaded, 0.)
                    + np.where(sunlit, w_sunlit * temp_limited_sunlit, 0.))

    gpp = assim + rd
    return gpp, rd, ci, temp_limited


def canopy_integral(lai, k):
    """

    Parameters
    ----------
    lai : float or array
        Leaf Area Index
    k : float or array
        Extinction coefficient

    Returns
    -------
    integral : float or array
        Integral function of extinction through a canopy layer
    References
    ----------
    .. [Wang1998] Wang, Y.-P., Leuning, R., 1998.
        A two-leaf model for canopy conductance, photosynthesis and partitioning
        of available energy I:
        Agricultural and Forest Meteorology 91, 89-111.
        https://doi.org/10.1016/S0168-1923(98)00061-6
    """
    # Eq. B5 in [Wang1998]_
    integral = (1. - np.exp(-lai * k)) / k
    return integral


def assim_tuzet(r_c,
                r_a,
                ca,
                vc_max,
                kc,
                ko,
                j_i,
                tes_star,
                rd,
                f_soil=0,
                tpu=np.nan,
                oi=OI):
    """Function to compute net assimilation and photosynthesis given canopy resistances
     without taking into account the stomatal conductance reduction
    associated with the leaf water potential

    Parameters
    ----------
    r_c : float or array_like
        Canopy resistance (stomatal + boundary layer) to CO2 (m2 s mol-1)
    r_a : float or array_like
        Aerodynamic resistance to CO2 (m2 s mol-1)
    ca : float or array_like
        Air CO2 concentration (micromol mol-1)
    vc_max : float or array_like
        Maximum catalytic activity of Rubisco in the presence of saturating
        levels of RuP^ and CO2 (micromol m-2 s-1)
    kc : float or array_like
        Michaelis constant for CO2 (no units)
    ko : float or array_like
        Michaelis constant for O2 (no units)
    j_i : float or array_like
        Electron transport rate for a given absorbed photon irradiance (micromol m-2 s-1)
    tes_star : float or array_like
        CO2 compensation point in absence of dark respiration (micromol mol-1)
    rd : float or array_like
        Mitocondrial respiration (micromol m-2 s-1)
    f_soil : float or array_like, optional
        Soil Respiration (micromol m-2 s-1), default = 0 (micromol m-2 s-1).
    tpu : float or array_like, optional
        Triose phosphate utilization rate (micromol m-2 s-1).
        Default NaN: no TPU limitation is applied
    oi : float or array_like, optional
        intercellular O2 mol fraction, default 210 mmol mol-1

    Returns
    -------
    assim : float or array_like
        Net Assimilation rate (micromol m-2 s-1)
    ci : float or array_like
        Leaf substomatal C02 concentration (micromol mol-1)
    temp_limited : bool or array_like
        Flag for cases with photosynthesis limited by Rubisco activity

    References
    ----------
    .. [Tuzet2003] Tuzet, A., Perrier, A., Leuning, R., 2003.
        A coupled model of stomatal conductance, photosynthesis and transpiration.
        Plant, Cell & Environment 26, 1097-1116.
        https://doi.org/10.1046/j.1365-3040.2003.01035.x
    """

    cv_term_1 = r_c * (ca + r_a * f_soil) / (r_a + r_c)
    cv_term_2 = r_a / (r_a + r_c)
    rd_scaled = r_c * rd
    # parameters for temp limitation (Eq. A1 in [Leuning_1995]_)
    vc_scaled = r_c * vc_max
    k_prime = kc * (1. + oi / ko)
    # Ci solution for temperature limitation
    a_t = cv_term_2 - 1.
    b_t = cv_term_1 + k_prime * (cv_term_2 - 1.) + rd_scaled - vc_scaled
    c_t = k_prime * (cv_term_1 + rd_scaled) + vc_scaled * tes_star
    ci_t_pos = (-b_t - np.sqrt(b_t**2 - 4 * a_t * c_t)) / (2. * a_t)

    # parameters for radiation limitation (Eq. A2 in [Leuning_1995]_)
    j_scaled = r_c * j_i / 4.
    # Ci solution for temperature limitation
    a_r = cv_term_2 - 1.
    b_r = cv_term_1 + 2. * tes_star * (cv_term_2 - 1.) + rd_scaled - j_scaled
    c_r = 2. * tes_star * (cv_term_1 + rd_scaled) + j_scaled * tes_star
    ci_r_pos = (-b_r - np.sqrt(b_r ** 2 - 4. * a_r * c_r)) / (2. * a_r)

    ci_sol = np.maximum(ci_r_pos, ci_t_pos)

    # TPU limitation: A = 3 TPU - Rd, intersected with the CO2 supply line
    # A = (cv_term_1 + (cv_term_2 - 1) ci) / r_c
    tpu = np.asarray(tpu, dtype=float)
    if np.any(np.isfinite(tpu)):
        ci_p = (r_c * (3. * tpu - rd) - cv_term_1) / (cv_term_2 - 1.)
        ci_sol = np.where(np.isfinite(ci_p), np.maximum(ci_sol, ci_p), ci_sol)

    temp_limited = ci_sol == ci_t_pos
    cv_sol = calc_cv(ci_sol, ca, r_c, r_a, f_soil)
    assim = (cv_sol - ci_sol) / r_c
    return assim, ci_sol, temp_limited


def calc_cv(ci, ca, r_alpha, ra, f_soil):
    """ Computes the CO2 concentration at the canopy-air interface,
    assuming CO2 flux interaction between the canopy, air and the soil/background.

    Parameters
    ----------
    ci : float or array_like
        Leaf substomatal C02 concentration (micromol mol-1)
    ca : float or array_like
        Atmospheric C02 concentration above the canopy (micromol mol-1)
    r_alpha : float or array_like
        Canopy resistance (stomatal+boundary) to CO2 transport (m2 s1 mol-1)
    ra : float or array_like
        Aerodynamic resistance to CO2 transport  (m2 s1 mol-1)
    f_soil : float or array_like
        Soil Respiration (micromol m-2 s-1), default = 0 (micromol m-2 s-1).
    Returns
    -------
    cv : float or array_like
        C02 concentration at the air-canopy interface (micromol mol-1)
    """
    cv = (ca / ra + ci / r_alpha + f_soil) / (1. / ra + 1. / r_alpha)
    return cv


def t_func(temp, cpar, delh):
    """Calculation of the parameters of Farquar equation under temperature
        limitation, based on [Bernacchi2001]_ equation.

    This equation assumes that, regardless of the amount of enzyme present or
    the activation state of the enzyme, the activity will continue to
    increase exponentially as temperature increases. [Bernacchi2001]_

    Parameters
    ----------
    temp : float or array_like
        Air temperature (K)
    cpar : float
        Normalized reference value at 25 degC (no units)
    delh : float
        Activation energy (J mol-1)

    Returns
    -------
    y : float or array_like
        Parameter adjusted to temperature response

    References
    ----------
    .. [Bernacchi2001] Bernacchi, C.J., Singsaas, E.L., Pimentel, C., Portis Jr,
        A.R. and Long, S.P., 2001.
        Improved temperature response functions for models of Rubisco-limited
        photosynthesis.
        Plant, Cell & Environment, 24(2), pp.253-259.
        https://doi.org/10.1111/j.1365-3040.2001.00668.x

    """
    y = np.exp(cpar - delh / (GAS_CONSTANT * temp))  # Eq. 8 in [Bernacchi2001]_
    return y


def t_func_bernacchi03(temp, k_25, delh):
    """Calculation of the parameters of Farquar equation under temperature
        limitation, based on [Bernacchi2001]_ equation.

    This equation assumes that, regardless of the amount of enzyme present or
    the activation state of the enzyme, the activity will continue to
    increase exponentially as temperature increases. [Bernacchi2001]_

    Parameters
    ----------
    temp : float or array_like
        Air temperature (K)
    k_25 : float
        Reference value at 25 degC
    delh : float
        Activation energy (J mol-1)

    Returns
    -------
    y : float or array_like
        Parameter adjusted to temperature response

    References
    ----------
    .. [Bernacchi2001] Bernacchi, C.J., Singsaas, E.L., Pimentel, C., Portis Jr,
        A.R. and Long, S.P., 2001.
        Improved temperature response functions for models of Rubisco-limited
        photosynthesis.
        Plant, Cell & Environment, 24(2), pp.253-259.
        https://doi.org/10.1111/j.1365-3040.2001.00668.x

    """
    y = k_25 * np.exp(delh * (temp - 298.15) / (GAS_CONSTANT * 298.15 * temp))  # Eq. 8 in [Bernacchi2001]_
    return y


def t_func_arrhenius(temp, k_25, delta_h, delta_hd=None, delta_s=490.):
    """Calculation of the parameters of Farquar equation under temperature
        limitation, based on [Medlyn2002]_ equation.

    Parameters
    ----------
    temp : float or array_like
        Air temperature (K)
    k_25 : float
        Reference value at 25 degC (micromol m-2 s-1)
    delta_h : float
        Activation energy (J mol-1)
    delta_hd : float, optional
        Deactivation energy (J mol-1).
        Default None: no high temperature inhibition is applied
    delta_s : float, optional
        Entropy term (J mol-1 K-1), only used if delta_hd is provided.
        Default 490 after [Bonan2011]_

    Returns
    -------
    y : float or array_like
        Parameter adjusted to temperature response (micromol m-2 s-1)

    References
    ----------
    .. [Medlyn2002] Medlyn, B.E., Dreyer, E., Ellsworth, D., Forstreuter, M.,
        Harley, P.C., Kirschbaum, M.U.F., Le Roux, X., Montpied, P.,
        Strassemeyer, J., Walcroft, A. and Wang, K., 2002.
        Temperature response of parameters of a biochemically based model of
        photosynthesis. II. A review of experimental data.
        Plant, Cell & Environment, 25(9), pp.1167-1179.
        https://doi.org/10.1046/j.1365-3040.2002.00891.x
    """
    f_t = temperature_function(temp, delta_h, t_ref=298.15)
    if delta_hd is None:
        f_d = 1
    else:
        f_d = temperature_inhibition(temp, delta_hd, delta_s, t_ref=298.15)

    y = k_25 * f_t * f_d
    return y


def temperature_function(temp, delta_h, t_ref=298.15):
    f_t = np.exp(delta_h * (1 - t_ref / temp) / (t_ref * GAS_CONSTANT))
    return f_t


def temperature_inhibition(temp, delta_hd, delta_s, t_ref=298.15):
    f_d = (1. + np.exp((t_ref * delta_s - delta_hd) / (t_ref * GAS_CONSTANT))) \
          / (1. + np.exp((temp * delta_s - delta_hd) / (temp * GAS_CONSTANT)))

    return f_d


def gs_solver(vpd,
              ca,
              vc_max,
              kc,
              ko,
              j_i,
              tes_star,
              rd,
              gs_model,
              gs_kw,
              oi=OI):
    """Function to compute net assimilation and photosynthesis at potential
    values,i.e. without taking into account the stomatal conductance reduction
    associated with the leaf water potential

    Parameters
    ----------
    vpd : float or array_like
        Vapor pressure deficit (mb)
    ca : float or array_like
        Air CO2 concentration (micromol mol-1)
    vc_max : float or array_like
        Maximum catalytic activity of Rubisco in the presence of saturating
        levels of RuP^ and CO2 (micromol m-2 s-1)
    kc : float or array_like
        Michaelis constant for CO2 (no units)
    ko : float or array_like
        Michaelis constant for O2 (no units)
    j_i : float or array_like
        Electron transport rate for a given absorbed photon irradiance (micromol m-2 s-1)
    tes_star : float or array_like
        CO2 compensation point in the absence of dark respiration (micromol mol-1)
    rd : float or array_like
        Mitocondrial respiration (micromol m-2 s-1)
    gs_model : int
        Stomatal conductance model to use: 0: LEUNING; 1: MEDLYN
    gs_kw : dict
        Stomatal conductance parameters, g0p being the minimum H2O
        conductance (mol m-2 s-1)
    oi : float
        intercellular O2 mol fraction (mmol mol-1)

    Returns
    -------
    gs : float or array_like
        CO2 Stomatal conductance (mol C02 m-2 s-1). NaN where no solution
        was found.
        Note that, unlike the other solvers, gs is returned first.
    assim : float or array_like
        Net Assimilation rate (micromol m-2 s-1)
    ci : float or array_like
        Leaf substomatal C02 concentration (micromol mol-1)

    References
    ----------
    .. [Leuning_1995] Leuning. A critical appraisal of a combined stomatal-
        photosynthesis model for C3 plants.
        Plant, Cell and Environment (1995) 18, 339-355
        https://doi.org/10.1111/j.1365-3040.1995.tb00370.x
    """

    vpd = _as_float_array(vpd)
    [ca, vc_max, j_i, tes_star, rd, kc, ko] = map(
        _check_default_parameter_size,
        [ca, vc_max, j_i, tes_star, rd, kc, ko], 7 * [vpd])
    gs_kw = {k: _check_default_parameter_size(v, vpd) for k, v in gs_kw.items()}

    if gs_model == LEUNING:
        model = gs_ball_berry_leuning
        # Compensation point
        gs_kw["tes"] = compensation_point(tes_star, vc_max, rd, kc, ko, oi=oi)
    elif gs_model == MEDLYN:
        model = gs_optimal_medlyn
    else:
        raise ValueError(f"Unknown gs_model {gs_model}")


    # parameters for temp limitation (Eq. A1 in [Leuning_1995]_)
    bb_t = kc * (1. + oi / ko)
    bb_r = 8. * tes_star

    # Initialize arrays
    # ci at which the Rubisco and RuBP-regeneration limited rates are equal.
    # Rubisco limitation applies below ci_eq only when 4 Vcmax > J, otherwise
    # it applies above it.
    ci_eq = (j_i * bb_t - vc_max * bb_r) / (vc_max * 4. - j_i * 1.)
    below_is_temp = vc_max * 4. > j_i
    ci_sol = np.full(vpd.shape, FILL_DATA)
    ci_prev = np.full(vpd.shape, FILL_DATA)
    w = np.zeros(ca.shape)
    # Initialize diff_prev as NaN to force at least one iteration
    diff_prev = np.full(vpd.shape, np.nan)

    for ci in np.linspace(0.98 * ca, 0.1 * ca, N_ELEMENTS_CI):
        temp = (ci < ci_eq) == below_is_temp
        # Assimilation temp limited(mol/ m2/s)
        # Rubisco-limited carboxylation rate
        w[temp] = w_func(ci[temp], tes_star[temp], vc_max[temp], bb_t[temp], 1.)
        # Assimilation rad limited(mol/ m2/s)
        # RuBP regeneration-limited carboxylation rate
        rad = ~temp
        w[rad] = w_func(ci[rad], tes_star[rad], j_i[rad], bb_r[rad], 4.)
        gs, assim = gs_leuning(rd, w, ca, ci, gs_kw["g0p"], upper_lim=0.8)
        gs2 = model(assim, ca, vpd, **gs_kw)
        gs2 /= GV_GC_RATIO
        diff = gs - gs2
        # Keep only the first crossing for each element
        j = np.logical_and.reduce((ci_sol == FILL_DATA, ci < 0.98 * ca,
                                   np.sign(diff) != np.sign(diff_prev)))
        ci_sol[j] = update_value(ci[j], ci_prev[j], diff[j], diff_prev[j])
        ci_prev = ci.copy()
        diff_prev = diff.copy()
        if np.all(ci_sol != FILL_DATA):
            break

    non_valid = ci_sol == FILL_DATA
    diff_prev = np.full(non_valid.shape, np.nan)

    for ci in np.linspace(1.01 * ca, 5 * ca, N_ELEMENTS_CI):
        temp = (ci < ci_eq) == below_is_temp
        # Assimilation temp limited(mol/ m2/s)
        # Rubisco-limited carboxylation rate
        w[temp] = w_func(ci[temp], tes_star[temp], vc_max[temp], bb_t[temp], 1.)
        # Assimilation rad limited(mol/ m2/s)
        # RuBP regeneration-limited carboxylation rate
        rad = ~temp
        w[rad] = w_func(ci[rad], tes_star[rad], j_i[rad], bb_r[rad], 4.)
        gs, assim = gs_leuning(rd, w, ca, ci, gs_kw["g0p"], upper_lim=0.8)
        gs2 = model(assim, ca, vpd, **gs_kw)
        gs2 /= GV_GC_RATIO
        diff = gs - gs2
        j = np.logical_and.reduce((ci_sol == FILL_DATA, ci > 1.02 * ca,
                                   np.sign(diff) != np.sign(diff_prev)))
        ci_sol[j] = update_value(ci[j], ci_prev[j], diff[j], diff_prev[j])
        ci_prev = ci.copy()
        diff_prev = diff.copy()
        if np.all(ci_sol != FILL_DATA):
            break

    # Elements without solution
    ci_sol[ci_sol == FILL_DATA] = np.nan
    temp = (ci_sol < ci_eq) == below_is_temp
    # Assimilation temp limited(mol/ m2/s)
    # Rubisco-limited carboxylation rate
    w[temp] = w_func(ci_sol[temp], tes_star[temp], vc_max[temp], bb_t[temp], 1.)
    # Assimilation rad limited(mol/ m2/s)
    # RuBP regeneration-limited carboxylation rate
    rad = ~temp
    w[rad] = w_func(ci_sol[rad], tes_star[rad], j_i[rad], bb_r[rad], 4.)
    gs, assim = gs_leuning(rd, w, ca, ci_sol, gs_kw["g0p"], upper_lim=0.8)
    return gs, assim, ci_sol



def gs_ball_berry(assim, ca, h, g0p, a_1):
    """
    Parameters
    ----------
    assim : float or array_like
        Net Assimilation rate (micromol m-2 s-1)
    ca : float or array_like
        Air CO2 concentration (micromol mol-1)
    h : float or array_like
        relative humididy (unitless)
    g0p : float
        Conductance at night (mol m-2 s-1)
    a_1 : float
        Conversion factor Leuning gs model

    Returns
    -------
    gs : float or array_like
        CO2 Stomatal conductance (mol/m2 s)

    References
    ----------

    """
    gs = g0p + a_1 * assim * h / ca
    return gs


def gs_ball_berry_leuning(assim,
                          ca,
                          vpd,
                          tes=0,
                          g0p=G0P,
                          a_1=A_GS,
                          d_0=D_0_GS,
                          fw=1):
    """
    Parameters
    ----------
    assim : float or array_like
        Net Assimilation rate (micromol m-2 s-1)
    ca : float or array_like
        Air CO2 concentration (micromol mol-1)
    tes : float or array_like
        CO2 compensation point (micromol mol-1)
    vpd : float or array_like
        Vapor pressure deficit (mb)
    g0p : float
        H2O Conductance at night (mol m-2 s-1)
    a_1 : float
        Conversion factor Leuning gs model
    d_0 : float
        Sensitivity of the stomata to VPD (mb)(Leuning,1995)
    fw : float or array_like
        Stress reduction factor of stomata conductance, default=1 (no stress)

    Returns
    -------
    gs : float or array_like
        H2O Stomatal conductance (mol/m2 s)

    References
    ----------
    .. [Leuning_1995] Leuning. A critical appraisal of a combined stomatal-
        photosynthesis model for C3 plants.
        Plant, Cell and Environment (1995) 18, 339-355
        https://doi.org/10.1111/j.1365-3040.1995.tb00370.x
    """
    # Eq. 8 in [Leuning1995]_
    gs = g0p + fw * (a_1 * assim) / ((ca - tes) * (1. + vpd / d_0))
    return gs


def gs_optimal_medlyn(assim,
                      ca,
                      vpd,
                      g_1=13.15,
                      g0p=0.01,
                      fw=1):
    """
    Parameters
    ----------
    assim : float or array_like
        Net Assimilation rate (micromol m-2 s-1)
    ca : float or array_like
        Air CO2 concentration (micromol mol-1)
    vpd : float or array_like
        Vapor pressure deficit (mb)
    g_1 : float
        slope parameter (mb**0.5), is inversely proportional to the square root of
        the carbon cost per unit water used by the plant
    g0p : float
        Minimum or cuticular conductance at night (mol H2O m-2 s-1)
    fw : float or array_like
        Stress reduction factor of stomata conductance, default=1 (no stress)

    Returns
    -------
    gs : float or array_like
        H2O Stomatal conductance (mol/m2 s)

    References
    ----------
    .. [Medlyn2011] Medlyn, B.E., Duursma, R.A., Eamus, D., Ellsworth, D.S.,
        Prentice, I.C., Barton, C.V.M., Crous, K.Y., de Angelis, P.,
        Freeman, M., Wingate, L., 2011.
        Reconciling the optimal and empirical approaches to modelling stomatal
        conductance. Global Change Biology 17, 2134-2144.
        https://doi.org/10.1111/j.1365-2486.2010.02375.x
    """
    # Avoid division by zero at saturation (VPD = 0)
    vpd = np.maximum(vpd, 1e-3)
    # Eq. 11 in [Medlyn2011]_
    gs = g0p + GV_GC_RATIO * fw * (1. + g_1 / np.sqrt(vpd)) * assim / ca
    gs = np.maximum(g0p, gs)
    return gs


def w_func(ci, tes_star, ab, bb, eb):
    """
    Parameters
    ----------
    ci : float or array_like
        Leaf substomatal CO2 concentration (micromol mol-1)
    tes_star : float or array_like
        CO2 compensation point in the absence of dark respiration (micromol mol-1)
    ab : float or array_like
        Numerator parameter in photosyntesis model
    eb : float or array_like
        Multiplier parameter to ci in denominator of photosyntesis model
    bb : float or array_like
        Second term of denominator of photosyntesys model

    Returns
    -------
    a_q : float or array_like
        Assimilation rate

    References
    ----------
    .. [Leuning_1995] Leuning. A critical appraisal of a combined stomatal-
        photosynthesis model for C3 plants.
        Plant, Cell and Environment (1995) 18, 339-355
        https://doi.org/10.1111/j.1365-3040.1995.tb00370.x
    """
    # (Eq. A1 or A2 in [Leuning_1995]_)
    a_q = (ab * (ci - tes_star)) / (eb * ci + bb)
    return a_q


def gs_leuning(rd, w, ca, ci, g0p, upper_lim=0.8):
    """
    Parameters
    ----------
    rd : float or array_like
        Respiration (micromol m-2 s-1)
    w : float or array_like
        gross rate of photosynthesis (micromol m-2 s-1)
    ca : float or array_like
        Air C02 concentration (micromol mol-1)
    ci : float or array_like
        Leaf substomatal CO2 concentration (micromol mol-1)
    g0p : float
        Conductance at night (mol m-2 s-1)
    upper_lim : float
        Maximum stomatal conductance (mol m-2 s-1)

    Returns
    -------
    gs : float or array_like
        CO2 Stomatal conductance (mol m-2 s-1)
    assim : float or array_like
        Net Assimilation rate  (micromol m-2 s-1)

    References
    ----------
    .. [Leuning_1995] Leuning. A critical appraisal of a combined stomatal-
        photosynthesis model for C3 plants.
        Plant, Cell and Environment (1995) 18, 339-355
        https://doi.org/10.1111/j.1365-3040.1995.tb00370.x
    """
    a = w - rd
    gs = np.clip(a / (ca - ci), g0p, upper_lim)  # Eq. 3a in [Leuning_1995]_
    # net assimilation (micromol/m2/s)
    assim = gs * (ca - ci)  # Eq. 3a in [Leuning_1995]_
    return gs, assim


def update_value(new_value, old_value, new_diff, old_diff):
    updated = new_value - new_diff * (old_value - new_value) / (
            old_diff - new_diff)
    return updated


def mmolh20_2_wm2(t_a):
    '''Calculates the conversion factor for transpiration rate from
    mmol H20 m^-2 s^-1 to Wm^-2.

    Parameters
    ----------
    t_a : float
        Air temperature (K).

    Returns
    -------
    k : float
        Conversion factor from  mmol m-2 s-1 to Wm-2.
    '''

    molar_weight = 18e-3  # H20 molar weight in kg

    lambda_v = met.calc_lambda(t_a)  # J kg-1
    k = 1e-3 * molar_weight * lambda_v
    return np.asarray(k)


def soil_respiration(t_s_k, f_soil_25=3., del_h=53e3):
    """Soil respiration based on an Arrhenius temperature response
    [Tuzet2003]_

    Parameters
    ----------
    t_s_k : float or array_like
        Soil temperature (Kelvin)
    f_soil_25 : float or array_like
        CO2 flux from the soil at T0 = 298 K, default = 3 micromol m-2 s-1
    del_h : float or array_like
        Activation energy, default = 53000 J mol -1,

    Returns
    -------
    f_soil : float or array_like
        Soil Respiration (micromol m-2 s-1)

    References
    ----------
    .. [Tuzet2003] Tuzet, A., Perrier, A., Leuning, R., 2003.
        A coupled model of stomatal conductance, photosynthesis and transpiration.
        Plant, Cell & Environment 26, 1097-1116.
        https://doi.org/10.1046/j.1365-3040.2003.01035.x
    """
    # Eq. A12 in [Tuzet2003]_
    f_soil = f_soil_25 * np.exp(del_h * (t_s_k - 298.15) / (GAS_CONSTANT * t_s_k * 298.15))
    return f_soil


def soil_respiration_lloyd(t_s_k, f_soil_ref=2., e_0=308.56, t_ref=283.15):
    """Soil respiration based on [Lloyd1994]_ temperature response

    Parameters
    ----------
    t_s_k : float or array_like
        Soil temperature (Kelvin)
    f_soil_ref : float or array_like
        CO2 flux from the soil at reference temperature,
        default = 2 micromol m-2 s-1 at 283.15K
    e_0 : float or array_like
        Temperature sensitivity (Kelvin), default = 308.56K
    t_ref : float or array_like
        Corresponding temperature reference (Kelvin) for f_soil_ref

    Returns
    -------
    f_soil : float or array_like
        Soil Respiration (micromol m-2 s-1)

    References
    ----------
    .. [Lloyd1994] Lloyd, J., Taylor, J.A., 1994.
        On the Temperature Dependence of Soil Respiration.
        Functional Ecology 8, 315.
        https://doi.org/10.2307/2389824
    """
    # Eq. 11 in [Lloyd1994]_
    f_soil = f_soil_ref * np.exp(e_0 * (1. / (t_ref - 227.13) - 1. / (t_s_k - 227.13)))
    return f_soil


def compensation_point(tes_star, vc_max, rd, kc, ko, oi=OI):
    """CO2 compensation point (micromol mol-1) in the presence of dark
    respiration, for Rubisco-limited photosynthesis."""
    k_prime = kc * (1. + oi / ko)
    tes = (tes_star * vc_max + rd * k_prime) / (vc_max - rd)
    return tes


def get_photosynthesis_params(t_k,
                              c_kc=None,
                              c_ko=None,
                              c_tes=None,
                              c_rd=None,
                              c_vcx=None,
                              c_jx=None,
                              c_tpu=None):
    """

    Parameters
    ----------
    t_k : float or array
        Temperature (Kelvin)
    c_kc : tuple
        Reference value at 25 degC  and activation energy (J mol-1) for
        Michaelis constant for CO2 (micromol mol-1).
        Default (404.9, 79430 J mol-1) after [Bonan2011]_
    c_ko : tuple
        Reference value at 25 degC  and activation energy (J mol-1) for
        Michaelis constant for O2 (mmol mol-1).
        Default (278.4, 36380 J mol-1) after [Bonan2011]_
    c_tes : tuple
        Reference value at 25 degC and activation energy (J mol-1) for
        CO2 compensation point in the absence of Rd (micromol mol-1)
        Default (42.75, 37830 J mol-1) after [Bonan2011]_
    c_rd : tuple
        Reference value at 25 degC  and activation energy (J mol-1) for
        respiration (micromol m-2 s-1), optionally followed by deactivation
        energy (J mol-1) and entropy term (J mol-1 K-1).
        Default (0.015 * Vcmax25, 46390, 150650, 490) after [Bonan2011]_
    c_vcx : tuple
        Reference value at 25 degC  and activation energy (J mol-1) for
        maximum catalytic activity of Rubisco in the presence of saturating
        amounts of RuBP and CO2 (micromol m-2 s-1), optionally followed by
        deactivation energy (J mol-1) and entropy term (J mol-1 K-1).
        Default (84.2, 65330, 149250, 485) after [Bonan2011]_
    c_jx : tuple
        Reference value at 25 degC  and activation energy (J mol-1) for
        maximum rate of electron transport at saturating irradiance (micromol m-2 s-1),
        optionally followed by deactivation energy (J mol-1) and entropy term.
        Default (1.97 * Vcmax25, 43540, 152040, 495) after [Bonan2011]_
    c_tpu : tuple
        Reference value at 25 degC  and activation energy (J mol-1) for
        maximum rate of Triose phosphate utilization (micromol m-2 s-1),
        optionally followed by deactivation energy (J mol-1) and entropy term.
        Default (21.46, 53100, 150650, 490) after [Bonan2011]_

    Returns
    -------
    vc_max, j_max, rd, kc, ko, tes_star, tpu : float or array_like
        Temperature-adjusted photosynthesis parameters

    """
    if c_kc is None:
        c_kc = DEFAULT_C_KC
    if c_ko is None:
        c_ko = DEFAULT_C_KO
    if c_tes is None:
        c_tes = DEFAULT_C_TES
    if c_rd is None:
        c_rd = DEFAULT_C_RD
    if c_vcx is None:
        c_vcx = DEFAULT_C_VCX
    if c_jx is None:
        c_jx = DEFAULT_C_JX
    if c_tpu is None:
        c_tpu = DEFAULT_C_TPU

    tes_star = t_func_arrhenius(t_k, *c_tes)  # CO2 compensation point in the absence of Rd  (micromol mol-1)
    kc = t_func_arrhenius(t_k, *c_kc)  # Michaelis constant for CO2 (no units)
    ko = t_func_arrhenius(t_k, *c_ko)  # Michaelis constant for O2 (no units)
    # maximum catalytic activity of Rubisco in the presence of saturating amounts
    # of RuBP and CO2 (micromol m-2 s-1)
    vc_max = t_func_arrhenius(t_k, *c_vcx)  # Arrhenius temperature function
    # maximum rate of electron transport at saturating irradiance (micromol m-2 s-1)
    j_max = t_func_arrhenius(t_k, *c_jx)  # Arrhenius temperature function
    # "Dark" respiration (micromol m-2 s-1)
    rd = t_func_arrhenius(t_k, *c_rd)  # Arrhenius temperature function
    ## rate of Pi release associated with triose phosphate utilization ()
    tpu = t_func_arrhenius(t_k, *c_tpu)  # Arrhenius temperature function

    return vc_max, j_max, rd, kc, ko, tes_star, tpu


def electron_transport_rate(apar, j_max, alpha=0.20, theta=0.95):
    """Electron transport rate (micromol m-2 s-1). Uses the non-rectangular
    hyperbola if theta is given, otherwise [vonCaemerer_1981]_."""
    if theta:
        j = j_hyperbolic(apar, j_max, alpha=alpha, theta=theta)
    else:
        j = j_voncaemmerer(apar, j_max, alpha=alpha)

    return j

def j_hyperbolic(apar, j_max, alpha=0.20, theta=0.95):
    """Compute electron transport rate based on [Farquhar_1984]_ non-rectangular
    hyperbolic function.

    $\theta J^2  - ( \alpha Q + J_{lmax} ) J + \alpha Q J_{lmax} = 0$

    Parameters
    ----------
    apar : float or array_like
        Absorbed photon flux density (micromol m-2 s-1)
    j_max : float or array_like
        Maximum electron transport rate (micromol m-2 s-1)
    alpha : float or array_like
        Quantum yield (mol electrons / mol quanta).
        Default 0.2 from [Leuning1995]_
    theta : float or array_like
        curvature of leaf response of electron transport to irradiance.
        Default 0.95 from [Leuning1995]_

    Returns
    -------
    j : float or array_like
        Electron transport rate (micromol m-2 s-1)

    References
    ---------.
    .. [Farquhar_1984] Farquhar, G.D. and Wong, S.C.,
        An empirical model of stomatal conductance. (1984)
        Functional Plant Biology, 11(3), pp.191-210.
        https://doi.org/10.1071/PP9840191
    .. [Leuning_1995] Leuning. A critical appraisal of a combined stomatal-
        photosynthesis model for C3 plants.
        Plant, Cell and Environment (1995) 18, 339-355
        https://doi.org/10.1111/j.1365-3040.1995.tb00370.x

    """
    b = -(alpha * apar + j_max)
    c = alpha * apar * j_max
    j = (-b - np.sqrt(b ** 2 - 4. * theta * c)) / (2. * theta)
    return j

def j_voncaemmerer(apar, j_max, alpha=0.20):
    """Compute electron transport rate based on [vonCaemerer_1981]_ function.

    $J = \alpha Q J_{max} / (\alpha Q + 2.1 J_{max})$

    Parameters
    ----------
    apar : float or array_like
        Absorbed photon flux density (micromol m-2 s-1)
    j_max : float or array_like
        Maximum electron transport rate (micromol m-2 s-1)
    alpha : float or array_like
        Quantum yield (mol electrons / mol quanta).
        Default 0.2 from [Leuning1995]_

    Returns
    -------
    j : float or array_like
        Electron transport rate (micromol m-2 s-1)

    References
    ---------.
    .. [vonCaemerer_1981] Von Caemmerer, S. V., & Farquhar, G. D.
        Some relationships between the biochemistry of photosynthesis and
        the gas exchange of leaves. .
        Planta (1981), 153(4), 376-387.
        https://doi.org/10.1007/BF00384257
    """
    j = alpha * apar * j_max / (alpha * apar + 2.1 * j_max)
    return j
