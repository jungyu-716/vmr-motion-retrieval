import numpy as np

from src.event_retrieval.dynamics import CONFIGS, dtw_statistics, motion_components, selection_curve


def synthetic_motion(frames=40):
    time = np.linspace(0, 1, frames, dtype=np.float32)
    joints = np.zeros((frames, 22, 3), dtype=np.float32)
    joints[:, :, 1] = np.linspace(0, 1.6, 22)[None]
    joints[:, :, 0] = np.linspace(-.3, .3, 22)[None]
    joints[:, 0, 1] = 1 + .3 * np.sin(np.pi * time)
    joints[:, 10:12, 1] = .1 + .2 * np.sin(np.pi * time)[:, None]
    joints[:, 7:12, 2] = np.sin(2 * np.pi * time)[:, None] * .2
    return joints


def test_components_preserve_root_height_and_are_finite():
    components = motion_components(synthetic_motion())
    assert set(components) == {"pose", "velocity_direction", "velocity_magnitude",
                               "acceleration_direction", "acceleration_magnitude", "root_height",
                               "root_vertical_velocity", "foot_height", "leg_speed", "phase"}
    assert all(value.shape[0] == 64 and np.isfinite(value).all() for value in components.values())
    assert np.ptp(components["root_height"]) > 0


def test_selection_curve_contract():
    curve = selection_curve(motion_components(synthetic_motion()))
    assert curve.shape[0] == 64
    assert curve.shape[1] > 132
    assert np.isfinite(curve).all()


def test_dtw_identity_and_perturbation():
    base = np.eye(5, dtype=np.float32)
    identity = dtw_statistics(base * 0)
    perturbed = dtw_statistics(base)
    assert identity == (0.0, 0.0)
    assert perturbed[0] > identity[0]
    assert perturbed[1] > identity[1]


def test_weights_nonnegative_and_named():
    assert len({config.name for config in CONFIGS}) == len(CONFIGS)
    for config in CONFIGS:
        values = list(config.__dict__.values())[1:]
        assert all(value >= 0 for value in values)
