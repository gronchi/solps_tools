import numpy as np
from scipy.special import voigt_profile, hyp2f1
from scipy.constants import m_u, eV, c

# ==============================================================================
# PHYSICAL CONSTANTS & CORE CONFIGURATIONS
# ==============================================================================
mD = m_u * 2.0141017778  # Deuterium mass (kg)
kb = eV       # Boltzmann constant in Joules/eV for temperature inputs in eV

_SIGMA2FWHM = 2 * np.sqrt(2 * np.log(2))  # Conversion factor: ~2.354820
LORENTZIAN_CUTOFF_GAMMA = 50.0            # Stark wing truncation cutoff (Cherab default)

# STARK_NORM_COEFFICIENT: Normalization constant for the modified Lorentzian profile.
# It is calculated using the Gauss hypergeometric function 2F1 to ensure the truncated 
# profile integrates to exactly 1.0 within the cutoff interval [-50 FWHM, +50 FWHM].
STARK_NORM_COEFFICIENT = 4 * LORENTZIAN_CUTOFF_GAMMA * hyp2f1(0.4, 1.0, 1.4, -(2.0 * LORENTZIAN_CUTOFF_GAMMA)**2.5)


# ==============================================================================
# GROUP 1: FUNDAMENTAL SHAPES & DOPPLER BROADENING
# ==============================================================================

def gauss(x, A, x0, w):
    """
    Standard normalized Gaussian line shape.

    Physics Motivation:
      Models thermal Doppler broadening arising from the Maxwell-Boltzmann velocity 
      distribution of emitting neutral atoms.

    Assumptions:
      * Emitting neutrals are in thermal equilibrium.
      * Isotropic velocity distribution.
    """
    return A / (np.sqrt(2 * np.pi) * w) * np.exp(-((x-x0) / w)**2 / 2)


def gwidth(T, lam0, mass_kg=None):
    """
    Computes Gaussian standard deviation (sigma) for thermal Doppler broadening.

    Parameters:
      T : float, Temperature in eV.
      lam0 : float, Central wavelength in nm (e.g., 656.279 nm for D-alpha).
      mass_kg: float, atomic mass in kg (defaults to Deuterium).

    Physics Motivation:
      Converts local neutral temperature into a wavelength-space Gaussian standard deviation.
    """
    mass = mD if mass_kg is None else mass_kg
    vwidth = np.sqrt(kb * T / mass)
    return lam0 * vwidth / c


def gauss_zeeman_angle(x, A, x0, sigma, B, cos2_theta):
    """
    Doppler-Zeeman lineshape with viewing angle dependence (without Stark broadening).

    Physics Motivation:
      Models the Zeeman splitting convolved purely with thermal Doppler broadening,
      excluding electron and ion microfield Stark effects. This is a crucial diagnostic
      baseline to isolate the contribution of Stark broadening to the overall profile shape.

    Assumptions:
      * Isotropic Doppler broadening (Gaussian).
      * Angular relative weights:
          Pi transition: 0.5 * sin^2(theta)
          Sigma transitions (each): 0.25 * sin^2(theta) + 0.5 * cos^2(theta)
      * Zeeman triplet splitting shift (0.02 * B nm).

    Limitations:
      * Completely neglects Stark broadening (which is significant at high density).
      * Integrated profile area over x is 2 * A (not convolved with a normalization factor of 0.5).
    """
    shift = 0.02 * B  # 0.02 nm per Tesla splitting for D-alpha
    sin2_theta = 1.0 - cos2_theta
    return sin2_theta * gauss(x, A, x0, sigma) + \
           0.5 * (1.0 + cos2_theta) * gauss(x, A, x0 + shift, sigma) + \
           0.5 * (1.0 + cos2_theta) * gauss(x, A, x0 - shift, sigma)


# ==============================================================================
# GROUP 2: LEGACY VOIGT & ZEEMAN LINE MODELS
# ==============================================================================

def voigt(x, A, x0, sigma, gamma):
    """
    Standard Voigt profile convolving Gaussian (Doppler) and Lorentzian (Stark).

    Physics Motivation:
      Serves as the traditional baseline for lineshape modeling where Doppler and 
      impact Stark broadening are assumed to be independent and convolved.

    Assumptions:
      * Stark broadening can be modeled as a standard impact Lorentzian (decaying as x^-2).
      * Doppler and Stark effects are statistically independent.

    Limitations:
      * Overestimates the far wings in high-density divertors because real Stark 
        broadening scales as x^-2.5 due to quasi-static microfield dynamics.
    """
    return A * voigt_profile(x - x0, sigma, gamma)


def voigt_zeeman_no_angle(x, A, x0, sigma, gamma, B):
    """
    Legacy Voigt Stark-Zeeman triplet splitting without viewing angle dependence.

    Physics Motivation:
      Simple model representing the Zeeman splitting of D-alpha emission under local 
      magnetic field B, assuming isotropic radiation weights (1.0 : 0.5 : 0.5).

    Assumptions:
      * Fixed radiation intensity ratios of 1.0 (unshifted pi) and 0.5 (each shifted sigma).
      * Simple Zeeman triplet splitting (delta_lambda = 0.02 * B nm).

    Limitations:
      * Does not conserve observed polarizations.
      * Fails to match the true core profile amplitude ratios when viewing direction 
        varies relative to the magnetic field vector.
    """
    shift = 0.02 * B  # 0.02 nm per Tesla splitting for D-alpha
    return voigt(x, A, x0, sigma, gamma) + \
           0.5 * voigt(x, A, x0 + shift, sigma, gamma) + \
           0.5 * voigt(x, A, x0 - shift, sigma, gamma)


def voigt_zeeman_angle(x, A, x0, sigma, gamma, B, cos2_theta):
    """
    Legacy Voigt Stark-Zeeman triplet splitting with viewing angle dependence.

    Physics Motivation:
      Implements classic dipole radiation angular distributions (pi and sigma transitions) 
      to determine the relative intensities of the Zeeman triplet components along 
      the observation line of sight.

    Assumptions:
      * Triplet splitting intensity weights:
          Pi transition: 0.5 * sin^2(theta)
          Sigma transitions (each): 0.25 * sin^2(theta) + 0.5 * cos^2(theta)
      * Triplet model is adequate (neglects fine-structure details).

    Limitations:
      * Inherits the standard Voigt Lorentzian wing overestimate.
    """
    shift = 0.02 * B  # 0.02 nm per Tesla splitting for D-alpha
    sin2_theta = 1.0 - cos2_theta
    return sin2_theta * voigt(x, A, x0, sigma, gamma) + \
           0.5 * (1.0 + cos2_theta) * voigt(x, A, x0 + shift, sigma, gamma) + \
           0.5 * (1.0 + cos2_theta) * voigt(x, A, x0 - shift, sigma, gamma)


# ==============================================================================
# GROUP 3: ADVANCED STARK-ZEEMAN MODELS (STARK_BROADENED_LINE)
# ==============================================================================

def StarkHa(ne):
    """
    Simple empirical Stark HWHM (Half-Width at Half-Maximum) scaling in nm.

    Parameters:
      ne : float, electron density in m^-3.
    """
    return 0.5 * (1.098 * (ne / 1e23)**0.680)

def Stark_cherab(ne, te=None, n_upper=3, n_lower=2):
    """
    Unified empirical Stark FWHM scaling using CHERAB's OpenADAS coefficients.

    Parameters:
      ne : float, electron density in m^-3.
      te : float, electron temperature in eV.
      n_upper : int, upper quantum number of the transition.
      n_lower : int, lower quantum number of the transition.
    """
    if te is None:
        te = 1.0
    else:
        te = np.asarray(te)
        te = np.where((te <= 1e-3) | np.isnan(te), 1.0, te)

    loman_ij_abc = {
        '32':  [0.7665, 0.064, 3.710e-18],
        '42':  [0.7803, 0.050, 8.425e-18],
        '52':  [0.6796, 0.030, 1.310e-15],
        '62':  [0.7149, 0.028, 3.954e-16],
        '72':  [0.7120, 0.029, 6.258e-16],
        '82':  [0.7159, 0.032, 7.378e-16],
        '92':  [0.7177, 0.033, 8.947e-16],
        '43':  [0.7449, 0.045, 1.330e-16],
        '53':  [0.7356, 0.044, 6.640e-16],
        '63':  [0.7118, 0.016, 2.481e-15],
        '73':  [0.7137, 0.029, 3.270e-15],
        '83':  [0.7133, 0.032, 4.343e-15],
        '93':  [0.7165, 0.033, 5.588e-15],
    }

    key = str(n_upper) + str(n_lower)
    if key not in loman_ij_abc:
        raise ValueError(f"No Stark coefficients available for transition {n_upper} -> {n_lower}")

    a_ij, b_ij, c_ij = loman_ij_abc[key]
    return c_ij * (ne ** a_ij) / (te ** b_ij)


# Legacy wrappers for backward compatibility
def StarkHa_cherab(ne, te=None):
    return Stark_cherab(ne, te, n_upper=3, n_lower=2)

def StarkHb_cherab(ne, te=None):
    return Stark_cherab(ne, te, n_upper=4, n_lower=2)

def StarkHg_cherab(ne, te=None):
    return Stark_cherab(ne, te, n_upper=5, n_lower=2)

def StarkHd_cherab(ne, te=None):
    return Stark_cherab(ne, te, n_upper=6, n_lower=2)


def stark_function(x, x0, lambda_1_2):
    """
    Normalized modified Lorentzian Stark shape used in Cherab, fully vectorized.
    """
    safe_lambda = np.where(lambda_1_2 > 0, lambda_1_2, 1.0)
    a = (0.5 * safe_lambda)**2.5
    norm = (0.5 * safe_lambda)**1.5 / STARK_NORM_COEFFICIENT
    val = norm / ((np.abs(x - x0))**2.5 + a)
    mask = (np.abs(x - x0) <= LORENTZIAN_CUTOFF_GAMMA * safe_lambda) & (lambda_1_2 > 0)
    return np.where(mask, val, 0.0)


def _StarkBroadenedProfile_fwhm(x, A, x0, fwhm_gauss, fwhm_lorentz):
    """
    Combines Doppler (Gaussian) and Stark (modified Lorentzian) profiles using 
    the pseudo-Voigt fit from B. Lomanowski et al., fully vectorized.
    """
    fg_le_fl = fwhm_gauss <= fwhm_lorentz
    
    safe_fl = np.where(fwhm_lorentz == 0, 1.0, fwhm_lorentz)
    safe_fg = np.where(fwhm_gauss == 0, 1.0, fwhm_gauss)
    
    fwhm_ratio = np.where(fg_le_fl, fwhm_gauss / safe_fl, fwhm_lorentz / safe_fg)
    
    fwhm_poly_coeff_gauss = [1., 0., 0.57575, 0.37902, -0.42519, -0.31525, 0.31718]
    fwhm_poly_coeff_lorentz = [1., 0.15882, 1.04388, -1.38281, 0.46251, 0.82325, -0.58026]
    weight_poly_coeff = [5.14820e-04, 1.38821e+00, -9.60424e-02, -3.83995e-02, -7.40042e-03, -5.47626e-04]

    fwhm_full_gauss = fwhm_poly_coeff_gauss[0]
    fwhm_full_lorentz = fwhm_poly_coeff_lorentz[0]
    for i in range(1, 7):
        fwhm_full_gauss += fwhm_poly_coeff_gauss[i] * fwhm_ratio**i
        fwhm_full_lorentz += fwhm_poly_coeff_lorentz[i] * fwhm_ratio**i
        
    fwhm_full_gauss = fwhm_full_gauss * fwhm_lorentz
    fwhm_full_lorentz = fwhm_full_lorentz * fwhm_gauss
    
    fwhm_full = np.where(fg_le_fl, fwhm_full_gauss, fwhm_full_lorentz)
    
    safe_fwhm_full = np.where(fwhm_full == 0, 1.0, fwhm_full)
    fwhm_lorentz_to_total = fwhm_lorentz / safe_fwhm_full
    
    safe_ratio_for_log = np.where(fwhm_lorentz_to_total > 0, fwhm_lorentz_to_total, 1.0)
    log_ratio = np.log(safe_ratio_for_log)
    
    poly_weight = weight_poly_coeff[0]
    for i in range(1, 6):
        poly_weight += weight_poly_coeff[i] * log_ratio**i
    lorentz_weight_poly = np.exp(poly_weight)
    
    lorentz_weight = np.where(fwhm_lorentz_to_total < 0.01, 0.0,
                              np.where(fwhm_lorentz_to_total > 0.999, 1.0, lorentz_weight_poly))
    
    gauss_weight = 1.0 - lorentz_weight
    
    profile_gauss = voigt(x, 1.0, x0, fwhm_full / _SIGMA2FWHM, 0.0)
    profile_stark = stark_function(x, x0, fwhm_full)
    
    profile = gauss_weight * profile_gauss + lorentz_weight * profile_stark
    
    both_zero = (fwhm_gauss == 0) & (fwhm_lorentz == 0)
    return np.where(both_zero, 0.0, A * profile)


def stark_zeeman_angle(x, A, x0, fwhm_gauss, fwhm_lorentz, B, cos2_theta, lam0=656.101):
    """
    Advanced Stark-Doppler-Zeeman model convolved, supporting vectorized inputs.
    """
    hc_ev_nm = 1239.84193
    bohr_magneton = 5.7883818e-5  # eV/T
    E_photon = hc_ev_nm / lam0
    
    A_arr = np.asarray(A)
    is_array = A_arr.ndim > 0
    
    if is_array:
        A_col = A_arr[:, np.newaxis]
        x0_col = np.asarray(x0)[:, np.newaxis] if np.asarray(x0).ndim > 0 else np.asarray(x0)
        fg_col = np.asarray(fwhm_gauss)[:, np.newaxis] if np.asarray(fwhm_gauss).ndim > 0 else np.asarray(fwhm_gauss)
        fl_col = np.asarray(fwhm_lorentz)[:, np.newaxis] if np.asarray(fwhm_lorentz).ndim > 0 else np.asarray(fwhm_lorentz)
        B_col = np.asarray(B)[:, np.newaxis] if np.asarray(B).ndim > 0 else np.asarray(B)
        cos2_theta_col = np.asarray(cos2_theta)[:, np.newaxis] if np.asarray(cos2_theta).ndim > 0 else np.asarray(cos2_theta)
        x_2d = np.asarray(x)[np.newaxis, :]
    else:
        A_col = A
        x0_col = x0
        fg_col = fwhm_gauss
        fl_col = fwhm_lorentz
        B_col = B
        cos2_theta_col = cos2_theta
        x_2d = x

    wl_sig_plus = hc_ev_nm / (E_photon - bohr_magneton * B_col)
    wl_sig_minus = hc_ev_nm / (E_photon + bohr_magneton * B_col)
    
    shift_plus = wl_sig_plus - lam0
    shift_minus = lam0 - wl_sig_minus
    
    sin2_theta = 1.0 - cos2_theta_col
    pi_weight = 0.5 * sin2_theta
    sigma_weight = 0.25 * sin2_theta + 0.5 * cos2_theta_col

    # Compute profile for each component
    profile_pi = _StarkBroadenedProfile_fwhm(x_2d, pi_weight, x0_col, fg_col, fl_col)
    profile_sig_plus = _StarkBroadenedProfile_fwhm(x_2d, sigma_weight, x0_col + shift_plus, fg_col, fl_col)
    profile_sig_minus = _StarkBroadenedProfile_fwhm(x_2d, sigma_weight, x0_col - shift_minus, fg_col, fl_col)

    return A_col * (profile_pi + profile_sig_plus + profile_sig_minus)


def StarkBroadenedProfile(x, A, line, ne, te, ti, B, cos2_theta, x0=0.0):
    """
    Unified StarkBroadenedProfile combining Stark, Doppler, Zeeman and polarization
    supporting both scalar and vectorized inputs.
    """
    lam0 = line.wavelength
    sigma = gwidth(ti, lam0)
    gamma = Stark_cherab(ne, te, n_upper=line.n_upper, n_lower=line.n_lower) / 2.0
    fwhm_gauss = _SIGMA2FWHM * sigma
    fwhm_lorentz = 2.0 * gamma
    return stark_zeeman_angle(x, A, x0, fwhm_gauss, fwhm_lorentz, B, cos2_theta, lam0=lam0)


def ParametrisedZeemanTriplet(x, A, line, ne, te, ti, B, cos2_theta, x0=0.0):
    """
    Parametrised Doppler-Zeeman Triplet lineshape convolved and polarized
    supporting both scalar and vectorized 1D array inputs.
    """
    lam0 = line.wavelength
    sigma = gwidth(ti, lam0)
    
    A_arr = np.asarray(A)
    is_array = A_arr.ndim > 0
    
    if is_array:
        A_col = A_arr[:, np.newaxis]
        x0_col = np.asarray(x0)[:, np.newaxis] if np.asarray(x0).ndim > 0 else np.asarray(x0)
        sigma_col = sigma[:, np.newaxis] if np.asarray(sigma).ndim > 0 else np.asarray(sigma)
        B_col = np.asarray(B)[:, np.newaxis] if np.asarray(B).ndim > 0 else np.asarray(B)
        cos2_theta_col = np.asarray(cos2_theta)[:, np.newaxis] if np.asarray(cos2_theta).ndim > 0 else np.asarray(cos2_theta)
        x_2d = np.asarray(x)[np.newaxis, :]
    else:
        A_col = A
        x0_col = x0
        sigma_col = sigma
        B_col = B
        cos2_theta_col = cos2_theta
        x_2d = x

    shift = 0.02 * B_col
    sin2_theta = 1.0 - cos2_theta_col
    local_shape_gauss = sin2_theta * gauss(x_2d, 1.0, x0_col, sigma_col) + \
                        0.5 * (1.0 + cos2_theta_col) * gauss(x_2d, 1.0, x0_col + shift, sigma_col) + \
                        0.5 * (1.0 + cos2_theta_col) * gauss(x_2d, 1.0, x0_col - shift, sigma_col)
    return A_col * (local_shape_gauss / 2.0)
