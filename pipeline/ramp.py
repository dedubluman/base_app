"""Speed ramp: source-time as a function of output time, with the hero moment at the centre of a slow-mo hold."""
import numpy as np

SRC_FPS, OUT_FPS = 15.0, 30.0


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)      # cubic ease in/out


def ramp_v(t_out, t_c, v_slow=0.4, hold=1.7, ease=0.5):
    """Speed multiplier (source s / output s) at output time t_out, hold centred on t_c."""
    a = t_c - hold / 2          # hold start
    b = t_c + hold / 2
    v = np.ones_like(t_out, dtype=np.float64)
    m = (t_out >= a - ease) & (t_out < a)
    v[m] = 1 + (v_slow - 1) * smoothstep((t_out[m] - (a - ease)) / ease)
    m = (t_out >= a) & (t_out <= b)
    v[m] = v_slow
    m = (t_out > b) & (t_out <= b + ease)
    v[m] = v_slow + (1 - v_slow) * smoothstep((t_out[m] - b) / ease)
    return v


def build(hero_src_frame, n_src, v_slow=0.4, hold=1.7, ease=0.5, pair_floor=None, dt=1 / 600.0):
    """Returns (u_k, t_k, info): fractional source-frame index for each 30-fps output frame.
    pair_floor: optional dict {source pair index: minimum speed} (artifact fallback = less slow-mo there)."""
    tau_end = (n_src - 1) / SRC_FPS
    tau_h = hero_src_frame / SRC_FPS

    def integrate(t_c):
        ts = np.arange(0, 40, dt)
        v = ramp_v(ts, t_c, v_slow, hold, ease)
        tau = np.zeros_like(ts)
        for i in range(1, len(ts)):
            vi = v[i]
            if pair_floor:
                p = int(min(max(tau[i - 1] * SRC_FPS, 0), n_src - 2))
                vi = max(vi, pair_floor.get(p, 0.0))
            tau[i] = tau[i - 1] + vi * dt
        return ts, tau

    # find t_c so that tau(t_c) == tau_h  (bisection; tau(t_c) is monotone in t_c)
    def solve(target_fn):
        lo, hi = 0.0, 40.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            ts, tau = integrate(mid)
            if target_fn(ts, tau, mid) < 0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    t_c = solve(lambda ts, tau, m: np.interp(m, ts, tau) - tau_h)
    ts, tau = integrate(t_c)
    end_hold = False
    if np.interp(t_c + hold / 2, ts, tau) > tau_end:
        # hero close to the end: keep the whole hold on screen and END IN SLOW MOTION (hold finishes at the last frame)
        t_c = solve(lambda ts, tau, m: np.interp(m + hold / 2, ts, tau) - tau_end)
        ts, tau = integrate(t_c)
        end_hold = True
    t_total = float(np.interp(tau_end, tau, ts))
    K = int(np.floor(t_total * OUT_FPS)) + 1
    tk = np.arange(K) / OUT_FPS
    u = np.interp(tk, ts, tau) * SRC_FPS
    return np.clip(u, 0, n_src - 1), tk, dict(t_c=t_c, t_total=t_total, tau_h=tau_h, hold=hold, ease=ease, v_slow=v_slow, end_in_slowmo=end_hold,
                                                  slow_start=t_c - hold / 2 - ease, hold_start=t_c - hold / 2, hold_end=t_c + hold / 2)
