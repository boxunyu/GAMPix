"""Single definition of the current feature set.

Imported by the correlation matrix, the importance scripts and the table plot so
the three never drift apart.

Groups
------
HER5   the five features of the advisor's `driftDistanceNN_v0`, taken verbatim
       from her CSV in `reference/`.
CO     the two coadded pulse widths (this work).
SHAPE  shape of the coadded pulse (this work): FWHM, 10-90 % rise, skewness.
EXTRA  cluster multiplicity used on its own (`n_tiles` has no information and is
       dropped).
"""

HER5 = ['charge_tile', 'charge_3sd_pixel', 'r_charge_3sd', 'fit_sigma_tile', 'dQdn']
CO = ['sig_pix_coadd', 'sig_til_coadd']
SHAPE = ['fwhm_til', 'fwhm_pix', 'rise_til', 'rise_pix', 'skew_til', 'skew_pix']
EXTRA = ['n_pixels']

ALL = HER5 + CO + SHAPE + EXTRA
TARGET = 'drift'

LABELS = {
    'charge_tile': 'charge_tile',
    'charge_3sd_pixel': 'charge_3sd_pixel',
    'r_charge_3sd': 'r_charge_3sd',
    'fit_sigma_tile': 'fit_sigma_tile',
    'dQdn': 'dQdn',
    'sig_pix_coadd': 'coadd width (pixel)',
    'sig_til_coadd': 'coadd width (tile)',
    'fwhm_pix': 'coadd FWHM (pixel)',
    'fwhm_til': 'coadd FWHM (tile)',
    'rise_pix': 'coadd rise time (pixel)',
    'rise_til': 'coadd rise time (tile)',
    'skew_pix': 'coadd skewness (pixel)',
    'skew_til': 'coadd skewness (tile)',
    'n_pixels': 'n_pixels',
    'drift': 'drift distance (target)',
}
