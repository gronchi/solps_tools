import numpy as np

class Line:
    """
    Represents an atomic transition line with metadata.
    """
    def __init__(self, element, charge, transition):
        """
        Initialize the Line object.

        Parameters:
          element : str or Element, e.g. 'deuterium' or 'hydrogen'.
          charge : int, charge of the emitting species (0 for neutral, 1 for singly ionized, etc.).
          transition : tuple, (upper_level, lower_level) e.g. (3, 2) for H-alpha.
        """
        self.element = element.lower() if isinstance(element, str) else getattr(element, 'name', '').lower()
        self.charge = charge
        self.transition = transition
        self.n_upper, self.n_lower = transition
        self.wavelength = self._get_wavelength()

    def _get_wavelength(self):
        """
        Derive rest wavelength (nm) for hydrogenic Balmer series or using the Rydberg formula.
        """
        key = (self.n_upper, self.n_lower)
        is_deuterium = 'deuterium' in self.element or 'd' in self.element

        # Standard Balmer series rest wavelengths
        if key == (3, 2):  # Alpha
            return 656.101 if is_deuterium else 656.279
        elif key == (4, 2):  # Beta
            return 486.136
        elif key == (5, 2):  # Gamma
            return 434.047
        elif key == (6, 2):  # Delta
            return 410.174
        else:
            # Fallback: hydrogenic Rydberg formula
            r_inf = 1.097373e7  # m^-1
            m_e = 1.0
            # Proton vs Deuteron mass in electron masses
            mass_ratio = 3670.48 if is_deuterium else 1836.15
            r_constant = r_inf / (1.0 + m_e / mass_ratio)

            z = self.charge + 1
            inv_lambda = r_constant * (z ** 2) * (1.0 / (self.n_lower**2) - 1.0 / (self.n_upper**2))
            return (1.0 / inv_lambda) * 1e9  # convert m to nm

    def __repr__(self):
        return f"Line({self.element.capitalize()}, charge={self.charge}, transition={self.n_upper}->{self.n_lower}, wl={self.wavelength:.3f}nm)"
