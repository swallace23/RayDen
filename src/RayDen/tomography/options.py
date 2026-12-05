from dataclasses import dataclass

from ..rt import CashKarpOptions


@dataclass(frozen=True)
class TomographyOptions:
    """Numerical options; lengths in km, times in ms/us, angles in degrees.

    save_movie_frames returns frame arrays rather than writing an archive.
    include_true_rays requires a true_density array supplied to the solve.
    background selects WFWC (magnetic field and collisions) or NFNC
    (density only) for ray tracing; Breit-Tuve uses neither tracer.
    density_mode selects "parameterization" (fit density_func parameters) or
    "grid" (fit log10 density at each reconstruction-grid node).
    adaptive supplies CashKarpOptions for adaptive integration.
    ray_batch_size caps the number of rays traced and differentiated together.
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
    density_mode: str = "grid"
    elevation_prior_sigma_deg: float = 5.0
    azimuth_prior_sigma_deg: float = 5.0
    horizontal_gradient_weight: float = 0.0
    horizontal_gradient_sigma_dex_per_100_km: float = 0.1
    background: str = "WFWC"
    fit_launch_angles: bool = True
    ray_dim: int = 3
    wfwc_mode: str = "O"
    adaptive: CashKarpOptions | None = None
    ray_batch_size: int = 64
