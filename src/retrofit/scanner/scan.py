"""High-level scanner orchestrator combining smooth trajectory, breadcrumbs, and boxes."""

from retrofit.scanner.boxes import extract_boxes
from retrofit.scanner.controller import scan_breadcrumbs
from retrofit.trajectory.smoother import build_trajectory
from retrofit.types import ScanResult, TraceData, Trajectory


def scan_trajectory(trajectory: Trajectory) -> ScanResult:
    """Drive the car across a prebuilt Trajectory and extract Alpha/Theta/Beta boxes."""
    bend_score, density, breadcrumbs = scan_breadcrumbs(trajectory)
    cuts, alphas, thetas, betas = extract_boxes(trajectory, bend_score)
    return ScanResult(
        trajectory=trajectory,
        breadcrumbs=breadcrumbs,
        density=density,
        alpha_cuts=cuts,
        alphas=alphas,
        thetas=thetas,
        betas=betas,
    )


def scan_trace(
    trace: TraceData,
    *,
    grid_size: int = 256,
    noise_std: float | None = None,
) -> ScanResult:
    """Smooth a sparse TraceData into a Trajectory and run the full car scan."""
    trajectory = build_trajectory(trace, grid_size=grid_size, noise_std=noise_std)
    return scan_trajectory(trajectory)
