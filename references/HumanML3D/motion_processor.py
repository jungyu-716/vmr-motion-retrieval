"""Wrapper module for HumanML3D process_file with all constants pre-loaded.

Usage:
    from motion_processor import process_file
    data, ground_positions, positions, l_velocity = process_file(joints_TJ3, 0.002)
    # data: (T-1, 263) HumanML3D standard feature
"""
import sys, os

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import numpy as np
import torch

# Import extracted functions (defines uniform_skeleton, process_file, recover_*)
import motion_processor_core as _mpc

# Constants used by process_file / uniform_skeleton
# (from motion_representation.ipynb CELL 5)
from paramUtil import t2m_raw_offsets, t2m_kinematic_chain

_mpc.l_idx1 = 5
_mpc.l_idx2 = 8
_mpc.face_joint_indx = [2, 1, 17, 16]
_mpc.n_raw_offsets = torch.from_numpy(t2m_raw_offsets)
_mpc.kinematic_chain = t2m_kinematic_chain

_mpc.fid_l = [7, 10]
_mpc.fid_r = [8, 11]
# Load precomputed tgt_offsets (STEP 6.0d output)
_tgt_path = os.path.join(_HERE, 'tgt_offsets.npy')
_mpc.tgt_offsets = torch.from_numpy(np.load(_tgt_path))

# Public API
process_file = _mpc.process_file
uniform_skeleton = _mpc.uniform_skeleton
recover_root_rot_pos = _mpc.recover_root_rot_pos
recover_from_rot = _mpc.recover_from_rot
recover_from_ric = _mpc.recover_from_ric

# Exposed constants for external use
tgt_offsets = _mpc.tgt_offsets
face_joint_indx = _mpc.face_joint_indx
kinematic_chain = _mpc.kinematic_chain
n_raw_offsets = _mpc.n_raw_offsets

_mean_path = os.path.join(_HERE, 'HumanML3D', 'Mean.npy')
_std_path = os.path.join(_HERE, 'HumanML3D', 'Std.npy')
mean = np.load(_mean_path).astype(np.float32)
std = np.load(_std_path).astype(np.float32)
_EPS = 1e-8

def normalize_features(features, eps=_EPS):
    """Apply HumanML3D dataset-wide (x - Mean) / (Std + eps) normalization.
    Input: (T-1, 263) or (T-1, 263) batch. Returns same shape."""
    return (features - mean) / (std + eps)

def process_file_normalized(positions, feet_thre=0.002):
    """process_file + normalize convenience wrapper.
    Returns (data_normalized, ground_positions, positions_transformed, l_velocity)."""
    data, gp, po, lv = _mpc.process_file(positions, feet_thre)
    return normalize_features(data), gp, po, lv

from scipy.interpolate import interp1d as _interp1d

def resample_to_target_fps(motion, original_fps, target_fps=20):
    """Linear temporal interpolation to target_fps. Shape-agnostic (T, ...) input."""
    if original_fps == target_fps:
        return motion.astype(np.float32)
    T = motion.shape[0]
    new_T = int(T * target_fps / original_fps)
    old_t = np.linspace(0, 1, T)
    new_t = np.linspace(0, 1, new_T)
    original_shape = motion.shape
    flat = motion.reshape(T, -1)
    interp_fn = _interp1d(old_t, flat, axis=0, kind='linear')
    resampled_flat = interp_fn(new_t)
    new_shape = (new_T,) + original_shape[1:]
    return resampled_flat.reshape(new_shape).astype(np.float32)

def process_video_query(joints_3d, original_fps, feet_thre=0.002):
    """End-to-end HumanML3D feature extraction from raw joints_3d.
    (1) FPS resample to 20fps, (2) process_file (uniform_skeleton + Put on Floor +
    XZ origin + face Z+ + IK + feature extraction), (3) Mean/Std normalization.
    Returns (data_normalized, ground_positions, positions_transformed, l_velocity)."""
    resampled = resample_to_target_fps(joints_3d, original_fps, target_fps=20)
    data, gp, po, lv = _mpc.process_file(resampled, feet_thre)
    return normalize_features(data), gp, po, lv
