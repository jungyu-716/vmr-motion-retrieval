"""
이전 selector 비교용 Salient Poses 구현.

선형 보간의 제곱 오차를 구간과 경로에 대해 합산한다.
U6의 균일 프레임 선택 및 D20의 bottleneck 선택과 별도다.
"""
import numpy as np


def _precompute_segment_errors(joints: np.ndarray) -> np.ndarray:
    """
    E[i, j] = sum_{t=i+1..j-1} || p_t - lerp(p_i, p_j, (t-i)/(j-i)) ||^2
    for all 0 <= i < j < T. E[i, i] = 0, E[i, i+1] = 0.
    """
    T = len(joints)
    E = np.zeros((T, T), dtype=np.float64)
    for i in range(T):
        for j in range(i + 2, T):
            n = j - i
            alpha = (np.arange(1, n) / n)[:, None, None]        # (n-1, 1, 1)
            interp = (1.0 - alpha) * joints[i] + alpha * joints[j]
            diff = joints[i + 1:j] - interp                     # (n-1, J, 3)
            E[i, j] = float(np.sum(diff * diff))
    return E


def _total_error(E: np.ndarray, S_sorted: list) -> float:
    return sum(E[S_sorted[i], S_sorted[i + 1]]
               for i in range(len(S_sorted) - 1))


def _greedy_init(E: np.ndarray, K: int) -> list:
    T = len(E)
    S = [0, T - 1]
    while len(S) < K:
        base = _total_error(E, sorted(S))
        best_t, best_gain = -1, 0.0
        for t in range(T):
            if t in S:
                continue
            new_S = sorted(S + [t])
            gain = base - _total_error(E, new_S)
            if gain > best_gain:
                best_gain, best_t = gain, t
        if best_t < 0:
            break
        S.append(best_t)
    return sorted(S)


def _dp_refine(E: np.ndarray, K: int) -> list:
    """
    C[i, k] = min error using k keyframes with first=0, last=i.
    """
    T = len(E)
    if K < 2 or K > T:
        raise ValueError(f"K must be in [2, T]; got K={K}, T={T}")
    INF = np.inf
    C = np.full((T, K + 1), INF, dtype=np.float64)
    back = np.full((T, K + 1), -1, dtype=np.int32)

    # k = 2: first at 0, last at i
    for i in range(1, T):
        C[i, 2] = E[0, i]
        back[i, 2] = 0

    # k >= 3
    for k in range(3, K + 1):
        for i in range(k - 1, T):
            best_cost, best_j = INF, -1
            for j in range(k - 2, i):
                cost = C[j, k - 1] + E[j, i]
                if cost < best_cost:
                    best_cost, best_j = cost, j
            C[i, k] = best_cost
            back[i, k] = best_j

    # Backtrack from (T-1, K)
    S = [T - 1]
    i, k = T - 1, K
    while k > 2:
        i = int(back[i, k])
        S.append(i)
        k -= 1
    S.append(0)
    return sorted(set(S))


def select_salient_poses(joints: np.ndarray, K: int,
                         use_dp: bool = True) -> np.ndarray:
    """
    joints: (T, J, 3) float array
    K: number of keyframes (K >= 2)
    use_dp: True → DP; False → greedy only
    return: sorted keyframe indices, shape (K,), first=0, last=T-1
    """
    if joints.ndim != 3:
        raise ValueError(f"joints must be (T, J, 3); got shape {joints.shape}")
    T = len(joints)
    if K >= T:
        return np.arange(T)
    if K < 2:
        raise ValueError(f"K must be >= 2; got {K}")

    E = _precompute_segment_errors(joints)
    S = _dp_refine(E, K) if use_dp else _greedy_init(E, K)

    if len(S) != K:
        raise RuntimeError(f"selected {len(S)} keyframes, expected {K}: {S}")
    return np.array(S, dtype=int)
