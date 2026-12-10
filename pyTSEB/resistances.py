# -*- coding: cp1252 -*-
# This file is part of pyTSEB for estimating the resistances to momentum and heat transport
# Copyright 2016 Hector Nieto and contributors listed in the README.md file.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.

"""
Created on Apr 6 2015
@author: Hector Nieto (hector.nieto@ica.csic.es)

DESCRIPTION
===========
This module includes functions for calculating the resistances for
heat and momentum trasnport for both One- and Two-Source Energy Balance models.
Additional functions needed in are imported from the following packages

* :doc:`meteo_utils` for the estimation of meteorological variables.
* :doc:`MO_similarity` for the estimation of the Monin-Obukhov length and stability functions.

PACKAGE CONTENTS
================
Resistances
-----------
* :func:`calc_R_A` Aerodynamic resistance.
* :func:`calc_R_S_Choudhury` [Choudhury1988]_ soil resistance.
* :func:`calc_R_S_McNaughton` [McNaughton1995]_ soil resistance.
* :func:`calc_R_S_Kustas` [Kustas1999]_ soil resistance.
* :func:`calc_R_x_Choudhury` [Choudhury1988]_ canopy boundary layer resistance.
* :func:`calc_R_x_McNaughton` [McNaughton1995]_ canopy boundary layer resistance.
* :func:`calc_R_x_Norman` [Norman1995]_ canopy boundary layer resistance.

Stomatal conductance
--------------------
* :func:`calc_stomatal_conductance_TSEB` TSEB stomatal conductance.
* :func:`molm2s1_2_ms1` Conversion factor from stomatal conductance from m s-1 to mol m-2 s-1.

Estimation of roughness
-----------------------
* :func:`calc_d_0` Zero-plane displacement height.
* :func:`calc_roughness` Roughness for different land cover types.
* :func:`calc_z_0M` Aerodynamic roughness lenght.
* :func:`raupach` Roughness and displacement height factors for discontinuous canopies.

"""

from math import pi

import numpy as np
from scipy.special import gammaln
from . import MO_similarity as MO
from . import meteo_utils as met
from . import net_radiation as rad

# ==============================================================================
# List of constants used in TSEB model and sub-routines
# ==============================================================================
# Landcover classes and values come from IGBP Land Cover Type Classification
CONIFER_E = 1
BROADLEAVED_E = 2
CONIFER_D = 3
BROADLEAVED_D = 4
FOREST_MIXED = 5
SHRUB_C = 6
SHRUB_O = 7
SAVANNA_WOODY = 8
SAVANNA = 9
GRASS = 10
WETLAND = 11
CROP = 12
URBAN = 13
CROP_MOSAIC = 14
SNOW = 15
BARREN = 16
WATER = 17

# Leaf stomata distribution
AMPHISTOMATOUS = 2
HYPOSTOMATOUS = 1
# von Karman's constant
KARMAN = 0.41
# acceleration of gravity (m s-2)
gravity = 9.8
# Universal gas constant (kPa m3 mol-1 K-1)
R_u = 0.0083144

CM_a = 0.01  # Choudhury and Monteith 1988 leaf drag coefficient
KN_b = 0.012  # Value propoesd in Kustas et al 1999
KN_c = 0.0038  # Coefficient from Kustas et al. 2016
KN_C_dash = 90.0  # value proposed in Norman et al. 1995


def calc_d_0(h_C):
    ''' Zero-plane displacement height

    Calculates the zero-plane displacement height based on a
    fixed ratio of canopy height.

    Parameters
    ----------
    h_C : float
        canopy height (m).

    Returns
    -------
    d_0 : float
        zero-plane displacement height (m).'''

    d_0 = h_C * 0.65

    return np.asarray(d_0)


def calc_roughness(LAI, h_C, w_C=1, landcover=CROP, f_c=None):
    ''' Surface roughness and zero displacement height for different vegetated surfaces.

    Calculates the roughness using different approaches depending we are dealing with
    crops or grasses (fixed ratio of canopy height) or shrubs and forests,depending of LAI
    and canopy shape, after [Schaudt2000]_

    Parameters
    ----------
    LAI : float
        Leaf (Plant) Area Index.
    h_C : float
        Canopy height (m)
    w_C : float, optional
        Canopy width to height ratio.
    landcover : int, optional
        landcover type, use 11 for crops, 10 for grass, 6/7 for shrubs,
        4 for conifer forests and 3 for broadleaved forests.

    Returns
    -------
    z_0M : float
        aerodynamic roughness length for momentum trasport (m).
    d : float
        Zero-plane displacement height (m).

    References
    ----------
    .. [Schaudt2000] K.J Schaudt, R.E Dickinson, An approach to deriving roughness length
        and zero-plane displacement height from satellite data, prototyped with BOREAS data,
        Agricultural and Forest Meteorology, Volume 104, Issue 2, 8 August 2000, Pages 143-155,
        http://dx.doi.org/10.1016/S0168-1923(00)00153-2.
    '''

    # Convert input scalars to numpy arrays
    LAI, h_C, w_C, landcover = map(np.asarray, (LAI, h_C, w_C, landcover))

    # Initialize fractional cover and horizontal area index
    lambda_ = np.zeros(LAI.shape)
    if f_c is None:
        f_c = np.zeros(LAI.shape)

        # Needleleaf canopies
        mask = np.logical_or(landcover == CONIFER_E, landcover == CONIFER_D)
        f_c[mask] = 1. - np.exp(-0.5 * LAI[mask])

        # Broadleaved canopies
        mask = np.logical_or.reduce((landcover == BROADLEAVED_E, landcover == BROADLEAVED_D,
                                     landcover == FOREST_MIXED, landcover == SAVANNA_WOODY))
        f_c[mask] = 1. - np.exp(-LAI[mask])

        # Shrublands
        mask = np.logical_or(landcover == SHRUB_O, landcover == SHRUB_C)
        f_c[mask] = 1. - np.exp(-0.5 * LAI[mask])

    # Needleleaf canopies
    mask = np.logical_or(landcover == CONIFER_E, landcover == CONIFER_D)
    lambda_[mask] = (2. / pi) * f_c[mask] * w_C[mask]

    # Broadleaved canopies
    mask = np.logical_or.reduce((landcover == BROADLEAVED_E, landcover == BROADLEAVED_D,
                                 landcover == FOREST_MIXED, landcover == SAVANNA_WOODY))
    lambda_[mask] = f_c[mask] * w_C[mask]

    # Shrublands
    mask = np.logical_or(landcover == SHRUB_O, landcover == SHRUB_C)
    lambda_[mask] = f_c[mask] * w_C[mask]
    
    del w_C, f_c
    # Calculation of the Raupach (1994) formulae
    z0M_factor, d_factor = raupach(lambda_)

    del lambda_

    # Calculation of correction factors from  Lindroth
    fz = np.asarray(0.3299 * LAI**1.5 + 2.1713)
    fd = np.asarray(1. - 0.3991 * np.exp(-0.1779 * LAI))

    # LAI <= 0
    fz[LAI <= 0] = 1.0
    fd[LAI <= 0] = 1.0

    # LAI >= 0.8775:
    fz[LAI >= 0.8775] = 1.6771 * np.exp(-0.1717 * LAI[LAI >= 0.8775]) + 1.
    fd[LAI >= 0.8775] = 1. - 0.3991 * np.exp(-0.1779 * LAI[LAI >= 0.8775])

    # Application of the correction factors to roughness and displacement
    # height
    z0M_factor = np.asarray(z0M_factor * fz)
    d_factor = np.asarray(d_factor * fd)

    del fz, fd
    # For crops and grass we use a fixed ratio of canopy height
    mask = np.logical_or.reduce((landcover == CROP, landcover == GRASS,
                                 landcover == SAVANNA, landcover == CROP_MOSAIC))
    z0M_factor[mask] = 1. / 8.
    d_factor[mask] = 0.65

    # Calculation of rouhgness length
    z_0M = np.asarray(z0M_factor * h_C)

    # Calculation of zero plane displacement height
    d = np.asarray(d_factor * h_C)

    # For barren surfaces (bare soil, water, etc.)
    mask = np.logical_or.reduce((landcover == WATER, landcover == URBAN,
                                 landcover == SNOW, landcover == BARREN))
    z_0M[mask] = 0.01
    d[mask] = 0

    return np.asarray(z_0M), np.asarray(d)


def calc_R_A(z_T, ustar, L, d_0, z_0H):
    ''' Estimates the aerodynamic resistance to heat transport based on the
    MO similarity theory.

    Parameters
    ----------
    z_T : float
        air temperature measurement height (m).
    ustar : float
        friction velocity (m s-1).
    L : float
        Monin Obukhov Length for stability
    d_0 : float
        zero-plane displacement height (m).
    z_0M : float
        aerodynamic roughness length for momentum trasport (m).
    z_0H : float
        aerodynamic roughness length for heat trasport (m).

    Returns
    -------
    R_A : float
        aerodyamic resistance to heat transport in the surface layer (s m-1).

    References
    ----------
    .. [Norman1995] J.M. Norman, W.P. Kustas, K.S. Humes, Source approach for estimating
        soil and vegetation energy fluxes in observations of directional radiometric
        surface temperature, Agricultural and Forest Meteorology, Volume 77, Issues 3-4,
        Pages 263-293, http://dx.doi.org/10.1016/0168-1923(95)02265-Y.
    '''

    # Convert input scalars to numpy arrays
    z_T, ustar, L, d_0, z_0H = map(np.asarray, (z_T, ustar, L, d_0, z_0H))
    R_A_log = np.asarray(np.log((z_T - d_0) / z_0H))

    # if L -> infinity, z./L-> 0 and there is neutral atmospheric stability
    # other atmospheric conditions
    L[L == 0] = 1e-36
    Psi_H = MO.calc_Psi_H((z_T - d_0) / L)
    Psi_H0 = MO.calc_Psi_H(z_0H / L)

    del L, z_0H, z_T

    # i = np.logical_and(z_star>0, z_T<=z_star)
    # Psi_H_star[i] = MO.calc_Psi_H_star(z_T[i], L[i], d_0[i], z_0H[i], z_star[i])

    i = ustar != 0
    R_A = np.asarray(np.ones(ustar.shape) * float('inf'))
    R_A[i] = (R_A_log[i] - Psi_H[i] + Psi_H0[i]) / (ustar[i] * KARMAN)
    return np.asarray(R_A)


def calc_R_S_Choudhury(u_star, h_C, z_0M, d_0, zm, z0_soil=0.01, alpha_w=2.5):
    ''' Aerodynamic resistance at the  soil boundary layer.

    Estimates the aerodynamic resistance at the  soil boundary layer based on the
    K-Theory model of [Choudhury1988]_.

    Parameters
    ----------
    u_star : float
        friction velocity (m s-1).
    h_C : float
        canopy height (m).
    z_0M : float
        aerodynamic roughness length for momentum trasport (m).
    d_0 : float
        zero-plane displacement height (m).
    zm : float
        height on measurement of wind speed (m).
    z0_soil : float, optional
        roughness length of the soil layer, use z0_soil=0.01.
    alpha_w : float, optional
        Heat diffusion coefficient, default=2.

    Returns
    -------
    R_S : float
        Aerodynamic resistance at the  soil boundary layer (s m-1).

    References
    ----------
    .. [Choudhury1988] Choudhury, B. J., & Monteith, J. L. (1988). A four-layer model
        for the heat budget of homogeneous land surfaces.
        Royal Meteorological Society, Quarterly Journal, 114(480), 373-398.
        http://dx/doi.org/10.1002/qj.49711448006.
    '''

    # Soil resistance eqs. 24 & 25 [Choudhury1988]_
    K_h = KARMAN * u_star * (h_C - d_0)
    del u_star
    R_S = ((h_C * np.exp(alpha_w) / (alpha_w * K_h))
           * (np.exp(-alpha_w * z0_soil / h_C) - np.exp(-alpha_w * (d_0 + z_0M) / h_C)))

    return np.asarray(R_S)


def calc_R_S_Haghighi(u, h_c, zm, rho, c_p, z0_soil=0.01, f_cover=0, w_C=1,
                      c_d=0.2, a_r=3, a_s=5, k=0.1):
    """ Aerodynamic resistance at the soil boundary layer.

    Estimates the aerodynamic resistance at the soil boundary layer based on the
    viscous sublayer model of [Haghighi2013]_ and [Haghighi2015]_, as adapted
    to TSEB by [Li2019]_ (their Eqs. 11-23).

    Parameters
    ----------
    u : float or array
        wind speed at height zm (m s-1).
    h_c : float or array
        canopy height (m).
    zm : float or array
        height of wind speed measurement (m).
    rho : float or array
        air density (kg m-3).
    c_p : float or array
        air heat capacity (J kg-1 K-1).
    z0_soil : float or array, optional
        roughness length of the bare soil (m), default 0.01.
    f_cover : float or array, optional
        vegetation cover fraction (0 = bare soil). Clipped to [0, 1-1e-6].
    w_C : float or array, optional
        canopy width to height ratio (Li et al. 2019 use 1.5).
    c_d : float, optional
        drag coefficient of the roughness elements, default 0.2.
    a_r, a_s, k : float, optional
        sheltering parameters of [Shao2008]_ (3, 5 and 0.1).

    Returns
    -------
    R_S : float or array
        Aerodynamic resistance at the soil boundary layer (s m-1).

    Notes
    -----
    * The roughness length of the fully covered surface is taken as z0sc = z0s,
      as in [Haghighi2015]_ (Eq. 19) and [Li2019]_ (Eq. 20).
    * g(alpha) (the c4 coefficient of [Haghighi2013]_, Eqs. 17-18) is evaluated
      as c2 * sqrt(c3) * Gamma(alpha + 3/2) / (Gamma(alpha + 1) * sqrt(alpha + 1)).
      This is the exact result of the integral in Eq. 14 of [Haghighi2013]_ and
      it is identical to the product form Pi(2*alpha + 1) of their Eq. 18 at
      integer alpha. The product form is not valid for non-integer alpha, and
      the mean shape parameter of Eq. 23 of [Li2019]_ is not an integer.

    References
    ----------
    .. [Li2019] Li, Yan, et al.
        "Evaluating Soil Resistance Formulations in Thermal-Based
        Two-Source Energy Balance (TSEB) Model:
        Implications for Heterogeneous Semiarid and Arid Regions."
        Water Resources Research 55.2 (2019): 1059-1078.
        https://doi.org/10.1029/2018WR022981.
    .. [Haghighi2015] Haghighi, Erfan, and Dani Or.
        "Interactions of bluff-body obstacles with turbulent airflows affecting
        evaporative fluxes from porous surfaces."
        Journal of Hydrology 530 (2015): 103-116.
        https://doi.org/10.1016/j.jhydrol.2015.09.048
    .. [Haghighi2013] Haghighi, E., and Dani Or.
        "Evaporation from porous surfaces into turbulent airflows:
        Coupling eddy characteristics with pore scale vapor diffusion."
        Water Resources Research 49.12 (2013): 8432-8442.
        https://doi.org/10.1002/2012WR013324.
    .. [Shao2008] Shao, Y., and Yang, Y. (2008). A theory for drag partition
        over rough surfaces. Journal of Geophysical Research, 113, F02S05.
    """

    # Define constants
    nu = 15.11e-6   # [m2 s-1]    kinematic viscosity of air
    k_a = 0.024     # [W m-1 K-1] thermal conductivity of air
    c_2 = 2.2
    c_3 = 112.

    # Broadcast and take float copies, so the caller's arrays are never modified
    u, h_c, zm, z0_soil, f_cover, w_C = [
        np.array(x, dtype=float) for x in
        np.broadcast_arrays(u, h_c, zm, z0_soil, f_cover, w_C)]

    f_cover = np.clip(f_cover, 0., 1. - 1e-6)
    veg = f_cover > 0

    # Roughness density (frontal area index) of cylindrical elements,
    # lambda = 4 * eta * h / (pi * d) [Haghighi2015, Eqs. 14 and 16]
    # with d = h_c * w_C. It does not depend on h_c, which avoids 0/0.
    lambda_ = np.where(veg, 4. * f_cover / (np.pi * w_C), 0.)
    h_c = np.where(veg, h_c, 0.)

    z_0sc = z0_soil  # roughness of the fully covered surface ~ z0s
    f_r = np.exp(-a_r * lambda_ / (1. - f_cover)**k)
    f_s = np.exp(-a_s * lambda_ / (1. - f_cover)**k)
    c_sgc = KARMAN**2 * (np.log((zm - h_c) / z_0sc))**-2
    c_sg = KARMAN**2 * (np.log(zm / z0_soil))**-2
    f_v = 1. + f_cover * (c_sgc / c_sg - 1.)

    # Drag of the roughness elements. For bare soil (h_c = 0) log(h_c / z0) is
    # undefined, but lambda_ = 0 there, so the element drag term is zero.
    h_safe = np.where(h_c > 0, h_c, z0_soil)
    beta = np.where(h_c > 0,
                    (c_d / KARMAN**2) * ((np.log(h_safe / z0_soil) - 1)**2 + 1),
                    0.)
    c_rg = beta * c_sg

    drag = (f_r * lambda_ * (1. - f_cover) * c_rg
            + (f_s * (1. - f_cover) + f_v * f_cover) * c_sg)
    alpha_mean = 0.3 / np.sqrt(drag) - 1
    u_star = u * np.sqrt(drag)

    # Dimensionless viscous sublayer thickness coefficient g(alpha), 20.6-22.8
    g_alpha = (c_2 * np.sqrt(c_3)
               * np.exp(gammaln(alpha_mean + 1.5) - gammaln(alpha_mean + 1.))
               / np.sqrt(alpha_mean + 1.))

    delta = g_alpha * nu / u_star
    r_s = rho * c_p * delta / k_a

    return np.asarray(r_s)

    

def calc_R_S_McNaughton(u_friction):
    ''' Aerodynamic resistance at the  soil boundary layer.

    Estimates the aerodynamic resistance at the  soil boundary layer based on the
    Lagrangian model of [McNaughton1995]_.

    Parameters
    ----------
    u_friction : float
        friction velocity (m s-1).

    Returns
    -------
    R_S : float
        Aerodynamic resistance at the  soil boundary layer (s m-1)

    References
    ----------
    .. [McNaughton1995] McNaughton, K. G., & Van den Hurk, B. J. J. M. (1995).
        A 'Lagrangian' revision of the resistors in the two-layer model for calculating
        the energy budget of a plant canopy. Boundary-Layer Meteorology, 74(3), 261-288.
        http://dx/doi.org/10.1007/BF00712121.

    '''

    R_S = 10.0 / u_friction
    return np.asarray(R_S)


def calc_R_S_Kustas(u_S, deltaT, params=None):
    """ Aerodynamic resistance at the  soil boundary layer.

    Estimates the aerodynamic resistance at the  soil boundary layer based on the
    original equations in TSEB [Kustas1999]_.

    Parameters
    ----------
    u_S : float
        wind speed at the soil boundary layer (m s-1).
    deltaT : float
        Surface to air temperature gradient (K).

    Returns
    -------
    R_S : float
        Aerodynamic resistance at the  soil boundary layer (s m-1).

    References
    ----------
    .. [Kustas1999] William P Kustas, John M Norman, Evaluation of soil and vegetation heat
        flux predictions using a simple two-source model with radiometric temperatures for
        partial canopy cover, Agricultural and Forest Meteorology, Volume 94, Issue 1,
        Pages 13-29, http://dx.doi.org/10.1016/S0168-1923(99)00005-2.
    """

    if params is None:
        params = {}

    # Set model parameters
    if "KN_b" in params:
        b = params["KN_b"]
    else:
        b = KN_b
    if "KN_c" in params:
        c = params['KN_c']
    else:
        c = KN_c

    # Convert input scalars to numpy arrays
    u_S, deltaT = map(np.asarray, (u_S, deltaT))

    deltaT = np.asarray(np.maximum(deltaT, 0.0))
    R_S = 1.0 / (c * deltaT**(1.0 / 3.0) + b * u_S)
    return np.asarray(R_S)


def calc_r_ss_Haghighi(u, h_c, zm, rho, c_p, z0_soil=0.01, f_cover=0, w_c=1,
                       theta=0.4, theta_res=0.1, phi=0.45, ps=0.001, n=1.5,
                       T_k=None):
    """ Soil surface resistance to evaporation.

    Resistance to water vapour transport from the soil, based on the
    diffusion-turbulence model of [Haghighi2013]_ (Eq. 19) with the effect of
    roughness elements on the friction velocity of [Haghighi2015]_ (Eqs. 15-20),
    plus a term for the liquid water supply to the surface.

    Parameters
    ----------
    u : float or array
        wind speed at height zm (m s-1).
    h_c : float or array
        canopy height (m).
    zm : float or array
        height of wind speed measurement (m).
    rho, c_p : float or array
        air density and heat capacity. Not used any more (see Notes), they are
        kept so existing calls do not break.
    z0_soil : float or array, optional
        roughness length of the bare soil (m), default 0.01.
    f_cover : float or array, optional
        vegetation cover fraction (0 = bare soil). Clipped to [0, 1-1e-6].
    w_c : float or array, optional
        canopy width to height ratio.
    theta : float or array, optional
        volumetric soil water content of the surface layer (m3 m-3).
    theta_res : float or array, optional
        residual water content (m3 m-3).
    phi : float or array, optional
        porosity / saturated water content (m3 m-3), must be <= 1.
    ps : float or array, optional
        mean particle size of the soil (m). The effective pore radius is taken
        as ps / 3 ([Haghighi2013]_, section 3.3).
    n : float or array, optional
        van Genuchten pore size distribution index (> 1).
    T_k : float or array, optional
        air temperature (K). If given, the vapour diffusivity and the kinematic
        viscosity are computed from [Haghighi2013]_ Eqs. 20-21. Otherwise the
        constants D = 2.82e-5 and nu = 15.11e-6 m2 s-1 are used.

    Returns
    -------
    r_ss : float or array
        Soil surface resistance to water vapour transport (s m-1).

    Notes
    -----
    * The vapour term is (delta + P*f(theta_surf)) / D, the inverse of the
      transfer coefficient in Eq. 19 of [Haghighi2013]_, and is already a
      resistance in s m-1. The earlier version multiplied the whole expression
      by rho * c_p / lambda_e (units kg m-3 K-1), which is not a unit
      conversion and made r_ss about three orders of magnitude too small.
    * P*f(theta_surf) = (ps/3) / sqrt(pi*theta_surf) * (sqrt(pi/(4*theta_surf)) - 1)
      is Eq. 10 of [Haghighi2013]_ with P = r*sqrt(pi) and r = ps/3. theta_surf
      is limited to (0, pi/4], the range of validity of Eq. 10.
    * The roughness of the fully covered surface is taken as z0sc = z0s
      ([Haghighi2015]_ Eq. 19). The drag ratio gamma = C_rg / C_sg is a constant
      150 (range 90-200 according to [Haghighi2015]_).
    * The liquid supply term 1.73e-5 / k_eff, k_sat = 0.0077 * n**7.35 (m d-1)
      and the factor 4 in k_eff are kept from the previous version. They are
      not in the project papers and have not been checked.

    References
    ----------
    .. [Haghighi2015] Haghighi, Erfan, and Dani Or.
        "Interactions of bluff-body obstacles with turbulent airflows affecting
        evaporative fluxes from porous surfaces."
        Journal of Hydrology 530 (2015): 103-116.
        https://doi.org/10.1016/j.jhydrol.2015.09.048
    .. [Haghighi2013] Haghighi, E., and Dani Or.
        "Evaporation from porous surfaces into turbulent airflows:
        Coupling eddy characteristics with pore scale vapor diffusion."
        Water Resources Research 49.12 (2013): 8432-8442.
        https://doi.org/10.1002/2012WR013324.
    """

    # Constants
    a_r = 3.        # [Shao and Yang 2008]
    a_s = 5.
    k = 0.1
    gamma = 150.    # C_rg / C_sg, 90-200 [Haghighi2015]
    f_alpha = 22.   # g(alpha), 20.6-22.8 [Haghighi2013]
    eps = 1e-6

    # Broadcast and take float copies, so the caller's arrays are never modified
    (u, h_c, zm, z0_soil, f_cover, w_c, theta, theta_res, phi, ps, n) = [
        np.array(x, dtype=float) for x in np.broadcast_arrays(
            u, h_c, zm, z0_soil, f_cover, w_c, theta, theta_res, phi, ps, n)]

    if np.any(n <= 1.):
        raise ValueError("n must be > 1 (van Genuchten, m = 1 - 1/n)")
    if np.any(phi <= theta_res):
        raise ValueError("phi must be larger than theta_res")

    if T_k is None:
        diff_w = 2.82e-5    # [m2 s-1] water vapour diffusivity in air
        nu = 15.11e-6       # [m2 s-1] kinematic viscosity of air
    else:
        T_k = np.asarray(T_k, dtype=float)
        diff_w = 1.49e-7 * T_k - 1.96e-5    # [Haghighi2013] Eq. 20
        nu = 9e-8 * T_k - 1.13e-5           # [Haghighi2013] Eq. 21

    # Pore-scale diffusion resistance, P * f(theta_surf), Eq. 10 [Haghighi2013]
    theta_surf = np.clip(theta - theta_res, eps, np.pi / 4.)
    p_f_theta = ((ps / 3.) / np.sqrt(np.pi * theta_surf)
                 * (np.sqrt(np.pi / (4. * theta_surf)) - 1.))

    # Effective hydraulic conductivity (van Genuchten - Mualem)
    s_rel = np.clip((theta - theta_res) / (phi - theta_res), 0., 1.)
    k_sat = (0.0077 * n**7.35) / (24. * 3600.)  # [m s-1]
    m = 1. - 1. / n
    k_eff = (4. * k_sat * np.sqrt(s_rel)
             * (1. - (1. - s_rel**(1. / m))**m)**2)

    # Friction velocity over the rough surface [Haghighi2015] Eq. 15
    f_cover = np.clip(f_cover, 0., 1. - eps)
    veg = f_cover > 0
    lambda_ = np.where(veg, 4. * f_cover / (np.pi * w_c), 0.)
    h_c = np.where(veg, h_c, 0.)

    z_0sc = z0_soil  # roughness of the fully covered surface ~ z0s
    f_r = np.exp(-a_r * lambda_ / (1. - f_cover)**k)
    f_s = np.exp(-a_s * lambda_ / (1. - f_cover)**k)
    c_sgc = KARMAN**2 * (np.log((zm - h_c) / z_0sc))**(-2)
    c_sg = KARMAN**2 * (np.log(zm / z0_soil))**(-2)
    f_v = 1. + f_cover * (c_sgc / c_sg - 1.)
    c_rg = gamma * c_sg
    u_star = u * np.sqrt(f_r * lambda_ * (1. - f_cover) * c_rg
                         + (f_s * (1. - f_cover) + f_v * f_cover) * c_sg)

    # Mean viscous sublayer thickness
    delta = f_alpha * nu / u_star

    with np.errstate(divide='ignore'):
        r_ss = (delta + p_f_theta) / diff_w + 1.73e-5 / k_eff

    return np.asarray(r_ss)


def calc_R_x_Choudhury(u_C, F, leaf_width, alpha_w=2.5):
    ''' Estimates aerodynamic resistance at the canopy boundary layer.

    Estimates the aerodynamic resistance at the canopy boundary layer based on the
    K-Theory model of [Choudhury1988]_.

    Parameters
    ----------
    u_C : float
        wind speed at the canopy interface (m s-1).
    F : float
        local Leaf Area Index.
    leaf_width : float
        efective leaf width size (m).
    alpha_w : float, optional
        Wind exctinction coefficient, default=2.5

    Returns
    -------
    R_x : float
        Aerodynamic resistance at the canopy boundary layer (s m-1).

    References
    ----------
    .. [Choudhury1988] Choudhury, B. J., & Monteith, J. L. (1988). A four-layer model
        for the heat budget of homogeneous land surfaces.
        Royal Meteorological Society, Quarterly Journal, 114(480), 373-398.
        http://dx/doi.org/10.1002/qj.49711448006.
    '''

    # Eqs. 29 & 30 [Choudhury1988]_
    R_x = (1.0 / (F * (2.0 * CM_a / alpha_w)
           * np.sqrt(u_C / leaf_width) * (1.0 - np.exp(-alpha_w / 2.0))))
    # R_x=(alpha_u*(sqrt(leaf_width/U_C)))/(2.0*alpha_0*LAI*(1.-exp(-alpha_u/2.0)))
    return np.asarray(R_x)


def calc_R_x_McNaughton(F, leaf_width, u_star):
    ''' Estimates aerodynamic resistance at the canopy boundary layer.

    Estimates the aerodynamic resistance at the canopy boundary layer based on the
    Lagrangian model of [McNaughton1995]_.

    Parameters
    ----------
    F : float
        local Leaf Area Index.
    leaf_width : float
        efective leaf width size (m).
    u_d_zm : float
        wind speed at the height of momomentum source-sink.

    Returns
    -------
    R_x : float
        Aerodynamic resistance at the canopy boundary layer (s m-1).

    References
    ----------
    .. [McNaughton1995] McNaughton, K. G., & Van den Hurk, B. J. J. M. (1995).
        A 'Lagrangian' revision of the resistors in the two-layer model for calculating
        the energy budget of a plant canopy. Boundary-Layer Meteorology, 74(3), 261-288.
        http://dx/doi.org/10.1007/BF00712121.
    '''

    C_dash = 130.0
    C_dash_F = C_dash / F
    # Eq. 30 in [McNaugthon1995]
    R_x = C_dash_F * (leaf_width / u_star)**0.5 + 0.36 / u_star
    return np.asarray(R_x)


def calc_R_x_Norman(LAI, leaf_width, u_d_zm, params=None):
    """ Estimates aerodynamic resistance at the canopy boundary layer.

    Estimates the aerodynamic resistance at the  soil boundary layer based on the
    original equations in TSEB [Norman1995]_.

    Parameters
    ----------
    F : float
        local Leaf Area Index.
    leaf_width : float
        efective leaf width size (m).
    u_d_zm : float
        wind speed at the height of momomentum source-sink. .

    Returns
    -------
    R_x : float
        Aerodynamic resistance at the canopy boundary layer (s m-1).

    References
    ----------
    .. [Norman1995] J.M. Norman, W.P. Kustas, K.S. Humes, Source approach for estimating
        soil and vegetation energy fluxes in observations of directional radiometric
        surface temperature, Agricultural and Forest Meteorology, Volume 77, Issues 3-4,
        Pages 263-293, http://dx.doi.org/10.1016/0168-1923(95)02265-Y.
    """

    if params is None:
        params = {}

    # Set model parameters
    if "KN_C_dash" in params:
        C_dash = params["KN_C_dash"]
    else:
        C_dash = KN_C_dash

    R_x = (C_dash / LAI) * (leaf_width / u_d_zm)**0.5
    return np.asarray(R_x)


def calc_r_r(p, ea, t_k):
    """ Calculates the resistance to radiative transfer

    Parameters
    ----------
    p : float or array
        Surface atmospheric pressure (mb)
    ea : float or array
        Vapour pressure (mb).
    t_k : float or array
        surface temperature (K)

    Returns
    -------
    r_r : float or array
        Resistance to radiative transfer (s m-1)

    References
    ----------
    .. [Monteith2008] Monteith, JL, Unsworth MH, Principles of Environmental
    Physics, 2008. ISBN 978-0-12-505103-5

    """

    rho = met.calc_rho(p, ea, t_k)
    cp = met.calc_c_p(p, ea)
    r_r = rho * cp / (4. * rad.SB * t_k**3)  # Eq. 4.7 of [Monteith2008]_
    return r_r


def calc_stomatal_resistance_TSEB(
        LE_C,
        LE,
        R_A,
        R_x,
        e_a,
        T_A,
        T_C,
        F,
        p=1013.0,
        leaf_type=1,
        f_g=1,
        f_dry=1):
    ''' TSEB Stomatal conductace

    Estimates the effective Stomatal conductace by inverting the
    resistance-based canopy latent heat flux from a Two source perspective

    Parameters
    ----------
    LE_C : float
        Canopy latent heat flux (W m-2).
    LE : float
        Surface (bulk) latent heat flux (W m-2).
    R_A : float
        Aerodynamic resistance to heat transport (s m-1).
    R_x : float
        Bulk aerodynamic resistance to heat transport at the canopy boundary layer (s m-1).
    e_a : float
        Water vapour pressure at the reference height (mb).
    T_A : float
        Air temperature at the reference height (K).
    T_C : float
        Canopy (leaf) temperature (K).
    F : float
        local Leaf Area Index.
    p : float, optional
        Atmospheric pressure (mb) use 1013.0 as default.
    leaf_type : int, optional
        type of leaf regarding stomata distribution.

            1=HYPOSTOMATOUS stomata in the lower surface of the leaf (default).
            2=AMPHISTOMATOUS, stomata in both surfaces of the leaf.
    f_g : float, optional
        Fraction of green leaves.
    f_dry : float, optional
        Fraction of dry (non-wet) leaves.

    Returns
    -------
    G_s : float
        effective leaf stomata conductance (s m-1).

    References
    ----------
    .. [Anderson2000] M.C. Anderson, J.M. Norman, T.P. Meyers, G.R. Diak, An analytical
        model for estimating canopy transpiration and carbon assimilation fluxes based on
        canopy light-use efficiency, Agricultural and Forest Meteorology, Volume 101,
        Issue 4, 12 April 2000, Pages 265-289, ISSN 0168-1923,
        http://dx.doi.org/10.1016/S0168-1923(99)00170-7.'''

    # Convert input scalars to numpy arrays
    LE_C, LE, R_A, R_x, e_a, T_A, T_C, F, p, leaf_type, f_g, f_dry = map(
        np.asarray, (LE_C, LE, R_A, R_x, e_a, T_A, T_C, F, p, leaf_type, f_g, f_dry))

    # Invert the bulk SW to obtain eb (vapor pressure at the canopy interface)
    rho = met.calc_rho(p, e_a, T_A)
    Cp = met.calc_c_p(p, e_a)
    Lambda = met.calc_lambda(T_A)
    psicr = met.calc_psicr(Cp, p, Lambda)
    e_ac = e_a + LE * R_A * psicr / (rho * Cp)
    # Calculate the saturation vapour pressure in the leaf in mb
    e_star = met.calc_vapor_pressure(T_C)
    # Ensure physical constrains in canopy-air vpd
    e_ac = np.clip(e_ac, 0, e_star)
    # Calculate the boundary layer canopy resisitance to water vapour (Anderson et al. 2000)
    # Invert the SW LE_S equation to calculate the bulk stomatal resistance
    # Boundary layer resistance to water vapour (Lhomme et al. 2012, 2013):
    # r_a,v = n * r_a,h, with n = 1 for amphistomatous leaves (both sides
    # transfer vapour) and n = 2 for hypostomatous leaves (one side only).
    # Since leaf_type is 1 (hypo) or 2 (amphi), n = 2 / leaf_type.
    n_bl = 2.0 / leaf_type
    R_xv = n_bl * R_x
    # Invert the SW LE_C equation to calculate the bulk stomatal resistance
    R_c = np.asarray((rho * Cp * (e_star - e_ac) / (LE_C * psicr)) - R_xv)
    K_c = np.asarray(f_dry * f_g * leaf_type)
    # Get the mean stomatal resistance (here LAI comes in as stomatal resistances
    # are in parallel: 1/Rc=sum(1/R_st)=LAI/Rst
    r_st = R_c * K_c * F
    # Ensure positive stomatal resistance
    r_st = np.maximum(r_st, 0)
    return np.asarray(r_st)


def calc_stomatal_conductance_TSEB(
        LE_C,
        LE,
        R_A,
        R_x,
        e_a,
        T_A,
        T_C,
        F,
        p=1013.0,
        leaf_type=1,
        f_g=1,
        f_dry=1,
        max_gs=1.5):
    ''' TSEB Stomatal conductace

    Estimates the effective Stomatal conductace by inverting the
    resistance-based canopy latent heat flux from a Two source perspective

    Parameters
    ----------
    LE_C : float
        Canopy latent heat flux (W m-2).
    LE : float
        Surface (bulk) latent heat flux (W m-2).
    R_A : float
        Aerodynamic resistance to heat transport (s m-1).
    R_x : float
        Bulk aerodynamic resistance to heat transport at the canopy boundary layer (s m-1).
    e_a : float
        Water vapour pressure at the reference height (mb).
    T_A : float
        Air temperature at the reference height (K).
    T_C : float
        Canopy (leaf) temperature (K).
    F : float
        local Leaf Area Index.
    p : float, optional
        Atmospheric pressure (mb) use 1013.0 as default.
    leaf_type : int, optional
        type of leaf regarding stomata distribution.

            1=HYPOSTOMATOUS stomata in the lower surface of the leaf (default).
            2=AMPHISTOMATOUS, stomata in both surfaces of the leaf.
    f_g : float, optional
        Fraction of green leaves.
    f_dry : float, optional
        Fraction of dry (non-wet) leaves.
    max_gs = float, optional
        Theoretical maximum stomatal conductance mol m-2 -1, default = 1.5,
        taken from  [McElwain2016]_ derived value for Laurus nobilis

    Returns
    -------
    G_s : float
        effective leaf stomata conductance (mol m-2 s-1).

    References
    ----------
    .. [Anderson2000] M.C. Anderson, J.M. Norman, T.P. Meyers, G.R. Diak, An analytical
        model for estimating canopy transpiration and carbon assimilation fluxes based on
        canopy light-use efficiency, Agricultural and Forest Meteorology, Volume 101,
        Issue 4, 12 April 2000, Pages 265-289, ISSN 0168-1923,
        http://dx.doi.org/10.1016/S0168-1923(99)00170-7.
    .. [McElwain2016] McElwain, J.C., Yiotis, C. and Lawson, T. (2016),
        Using modern plant trait relationships between observed and theoretical
        maximum stomatal conductance and vein density to examine patterns of
        plant macroevolution.
        New Phytologist, 209: 94-103
        https://doi.org/10.1111/nph.13579
    '''

    # Get the mean stomatal resistance
    rst = calc_stomatal_resistance_TSEB(
        LE_C,
        LE,
        R_A,
        R_x,
        e_a,
        T_A,
        T_C,
        F,
        p=p,
        leaf_type=leaf_type,
        f_g=f_g,
        f_dry=f_dry)

    # and the mean leaf conductance is the reciprocal of R_st (m s-1)
    g_s = np.full(rst.shape, np.nan)
    valid = np.logical_and(np.isfinite(rst), rst > 0)
    g_s[valid] = 1.0 / rst[valid]
    g_s[valid] = g_s[valid] / molm2s1_2_ms1(T_A[valid], p=p[valid])
    g_s[valid] = np.clip(g_s[valid], 0, max_gs)
    return np.asarray(g_s)


def molm2s1_2_ms1(T_C, p=1013.25):
    '''Calculates the conversion factor for stomatal conductance
    from mol m-2 s-1. to m s-1.

    Parameters
    ----------
    T_C : float
        Leaf temperature (K).
    p : float, optional
        Atmospheric pressure (mb), default = 1013 mb.

    Returns
    -------
    k : float
        Conversion factor from  mol m-2 s-1. to m s-1

    References
    ----------
    [Kimball2015] Kimball, B. A., White, J. W., Ottman, M. J., Wall, G. W., Bernacchi, C. J.,
        Morgan, J., & Smith, D. P. (2015). Predicting canopy temperatures and infrared heater energy
        requirements for warming field plots. Agronomy Journal, 107(1), 129-141
        http://dx.doi.org/10.2134/agronj14.0109.
    '''

    k = (R_u * T_C) / (0.1 * p)  # from mol m-2 s-1
    return np.asarray(k)


def calc_z_0H(z_0M, kB=0):
    """Estimate the aerodynamic routhness length for heat trasport.

    Parameters
    ----------
    z_0M : float
        aerodynamic roughness length for momentum transport (m).
    kB : float
        kB parameter, default = 0.

    Returns
    -------
    z_0H : float
        aerodynamic roughness length for momentum transport (m).

    References
    ----------
    .. [Norman1995] J.M. Norman, W.P. Kustas, K.S. Humes, Source approach for estimating
        soil and vegetation energy fluxes in observations of directional radiometric
        surface temperature, Agricultural and Forest Meteorology, Volume 77, Issues 3-4,
        Pages 263-293, http://dx.doi.org/10.1016/0168-1923(95)02265-Y.
    """

    z_0H = z_0M / np.exp(kB)
    return np.asarray(z_0H)


def calc_z_0M(h_C):
    """ Aerodynamic roughness lenght.

    Estimates the aerodynamic roughness length for momentum trasport
    as a ratio of canopy height.

    Parameters
    ----------
    h_C : float
        Canopy height (m).

    Returns
    -------
    z_0M : float
        aerodynamic roughness length for momentum transport (m).
    """

    z_0M = h_C * 0.125
    return np.asarray(z_0M)


def raupach(lambda_):
    """Roughness and displacement height factors for discontinuous canopies

    Estimated based on the frontal canopy leaf area, based on Raupack 1994 model,
    after [Schaudt2000]_

    Parameters
    ----------
    lambda_ : float
        roughness desnsity or frontal area index.

    Returns
    -------
    z0M_factor : float
        height ratio of roughness length for momentum transport
    d_factor : float
        height ratio of zero-plane displacement height

    References
    ----------
    .. [Schaudt2000] K.J Schaudt, R.E Dickinson, An approach to deriving roughness length
        and zero-plane displacement height from satellite data, prototyped with BOREAS data,
        Agricultural and Forest Meteorology, Volume 104, Issue 2, 8 August 2000, Pages 143-155,
        http://dx.doi.org/10.1016/S0168-1923(00)00153-2.
    """

    # Convert input scalar to numpy array
    lambda_ = np.asarray(lambda_)
    z0M_factor = np.zeros(lambda_.shape)
    d_factor = np.asarray(np.zeros(lambda_.shape) + 0.65)

    # Calculation of the Raupach (1994) formulae
    # if lambda_ > 0.152:
    i = lambda_ > 0.152
    z0M_factor[i] = ((0.0537 / (lambda_[i]**0.510))
                     * (1. - np.exp(-10.9 * lambda_[i]**0.874)) + 0.00368)
    # else:
    z0M_factor[~i] = 5.86 * np.exp(-10.9 * lambda_[~i]**1.12) * lambda_[~i]**1.33 + 0.000860
    # if lambda_ > 0:
    i = lambda_ > 0
    d_factor[i] = 1. - \
        (1. - np.exp(-np.sqrt(15.0 * lambda_[i]))) / np.sqrt(15.0 * lambda_[i])

    return np.asarray(z0M_factor), np.asarray(d_factor)


def resistance_2_see(r_0, r_v, r_v_min=0):
    """
    Evaporation resistance to evaporative efficiency

    Parameters
    ----------
    r_0 : float or array
        Bulk aerodynamic resistance (m s-1)
    r_v : float or array
        Actual resistance to evaporation (m s-1)
    r_v_min : float or array
        Minimum resistance to evaporation  (m s-1)
        (e.g. minimum stomatal resistance)

    Returns
    -------
    see : float or array
        Evaporative efficiency (0--1)
    """
    see = (r_0 + r_v_min) / (r_0 + r_v)
    return see


def see_2_resistance(see, r_0, r_v_min=0):
    """
    Evaporative efficiency to evaporation resistance

    Parameters
    ----------
    see : float or array
        Evaporative efficiency (0--1)
    r_0 : float or array
        Bulk aerodynamic resistance (m s-1)
    r_v_min : float or array
        Minimum resistance to evaporation  (m s-1)
        (e.g. minimum stomatal resistance)

    Returns
    -------
    r_v : float or array
        Actual resistance to evaporation (m s-1)

    """
    r_v = (r_0 * (1 - see) + r_v_min) / see
    return r_v


def kB_brutsaert(u_star, z_0m, t_a_k, p_mb=1013.25):
    """kB^-1 for bluff-rough (bare soil) surfaces, Brutsaert (1982)."""
    # Roughness Reynolds number
    re_star = u_star * z_0m / met.kinematic_viscosity(t_a_k, p_mb)
    return 2.46 * re_star ** 0.25 - np.log(7.4)