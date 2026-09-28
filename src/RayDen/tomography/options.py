from dataclasses import dataclass


@dataclass(frozen=True)
class TomographyOptions:
    """Numerical options; lengths in km, times in ms/us, angles in degrees.

    save_movie_frames returns frame arrays rather than writing an archive.
    include_true_rays requires a true_density array supplied to the solve.
    """
    n_steps: int = 300
    t_max_ms: float = 5.0
    launch_alt_km: float = 0.01
    density_taper_km: float = 10.0
    horizontal_scale_km: float = 5.0
    vertical_scale_km: float = 5.0
    prior_sigma_dex: float = 0.5
    regularization_weight: float = 1.0
    max_steps: int = 20
    rtol: float = 1e-05
    atol: float = 1e-05
    save_movie_frames: bool = False
    movie_frame_stride: int = 1
    include_true_rays: bool = False
    breit_tuve: bool = False
    time_scale_us: float = 10.0
    chapman: bool = False
    chapman_log10_nm_sigma: float = 0.5
    chapman_hm_sigma_km: float = 50.0
    chapman_log_h_sigma: float = 0.5
    elevation_prior_sigma_deg: float = 5.0
    azimuth_prior_sigma_deg: float = 5.0
    horizontal_gradient_weight: float = 0.0
    horizontal_gradient_sigma_dex_per_100_km: float = 0.1
