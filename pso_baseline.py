import os
import time
import numpy as np
import pandas as pd

# ==========================================
# 1. LOAD & CLEAN THE DHAHRAN DATASET
# ==========================================
def load_traffic_data(csv_path="dhahran_traffic_signal_data_9Qhr8V.csv"):
    # Fallback in case teammate renamed the file to dhahran_traffic_signal_data.csv
    if not os.path.exists(csv_path) and os.path.exists("dhahran_traffic_signal_data.csv"):
        csv_path = "dhahran_traffic_signal_data.csv"
    return pd.read_csv(csv_path).fillna(0)


def get_intersection_data(df, intersection_id):
    sub = df[df["intersection"] == intersection_id].copy()
    # Ensure consistent phase order: NB, SB, WB, EB
    order = ["NB", "SB", "WB", "EB"]
    sub["approach"] = pd.Categorical(
        sub["approach"], categories=order, ordered=True
    )
    sub = sub.sort_values("approach")

    # Total arrival flow rate q (veh/s) = (through + left + right) / 3600
    q = (
        sub["through_veh_h"] + sub["left_veh_h"] + sub["right_veh_h"]
    ).values / 3600.0

    # Saturation flow rate s (veh/s) -> 3 lanes per approach = 5400 veh/h = 1.5 veh/s
    s = np.full(4, 1.5)

    # Current field timings for baseline comparison
    current_g = sub["green_s"].values
    current_L = (sub["yellow_s"] + sub["all_red_s"]).sum()
    return q, s, current_g, current_L


# ==========================================
# 2. DELAY FITNESS FUNCTION (WEBSTER / HCM)
# ==========================================
def calculate_delay(g, q, s, L=20.0, min_c=60.0, max_c=180.0):
    """
    Calculates average intersection delay (s/veh).
    g: array of 4 green times [g_NB, g_SB, g_WB, g_EB]
    """
    C = np.sum(g) + L  # Total cycle length (s)

    # Penalty if cycle length violates [60, 180] constraint
    penalty = 0.0
    if C < min_c:
        penalty += 1000.0 * (min_c - C) ** 2
    elif C > max_c:
        penalty += 1000.0 * (C - max_c) ** 2

    total_delay_veh_s = 0.0
    for i in range(4):
        lambda_i = g[i] / C  # Effective green ratio
        capacity_i = s[i] * lambda_i  # Approach capacity (veh/s)
        x_i = q[i] / capacity_i  # Degree of saturation (v/c ratio)

        # Penalize oversaturation (x_i >= 0.98) so PSO avoids gridlock timings
        if x_i >= 0.98:
            penalty += 5000.0 * (x_i - 0.95) ** 2
            x_eff = 0.98
        else:
            x_eff = x_i

        # Uniform delay (d1) + Incremental/Overflow delay (d2)
        d1 = (0.5 * C * (1.0 - lambda_i) ** 2) / (1.0 - (x_eff * lambda_i))
        d2 = 900.0 * 0.25 * (
            (x_eff - 1.0)
            + np.sqrt((x_eff - 1.0) ** 2 + (4.0 * x_eff) / (capacity_i * 3600.0 * 0.25))
        )

        d_i = d1 + d2
        total_delay_veh_s += d_i * q[i]

    avg_delay = total_delay_veh_s / np.sum(q)
    return avg_delay + penalty


# ==========================================
# 3. PARTICLE SWARM OPTIMIZATION (PSO)
# ==========================================
def run_pso(
    q,
    s,
    n_particles=40,
    n_iters=100,
    min_g=8.0,
    max_g=45.0,
    min_c=60.0,
    max_c=180.0,
    w=0.72,
    c1=1.49,
    c2=1.49,
    seed=42,
):

    start_time = time.time()
    dim = 4  # 4 green phases: NB, SB, WB, EB

    # Initialize positions randomly within [min_g, max_g] and velocities
    np.random.seed(seed)
    pos = np.random.uniform(min_g, max_g, size=(n_particles, dim))
    vel = np.random.uniform(-5.0, 5.0, size=(n_particles, dim))

    # Evaluate initial swarm
    pbest_pos = pos.copy()
    pbest_val = np.array([calculate_delay(p, q, s, min_c=min_c, max_c=max_c) for p in pos])

    gbest_idx = np.argmin(pbest_val)
    gbest_pos = pbest_pos[gbest_idx].copy()
    gbest_val = pbest_val[gbest_idx]

    history = []

    for it in range(n_iters):
        r1 = np.random.rand(n_particles, dim)
        r2 = np.random.rand(n_particles, dim)

        # Update velocity and position
        vel = (
            w * vel
            + c1 * r1 * (pbest_pos - pos)
            + c2 * r2 * (gbest_pos - pos)
        )
        pos = pos + vel

        # Enforce green-time bounds [8s, 45s]
        pos = np.clip(pos, min_g, max_g)

        # Evaluate fitness
        for i in range(n_particles):
            val = calculate_delay(pos[i], q, s, min_c=min_c, max_c=max_c)
            if val < pbest_val[i]:
                pbest_val[i] = val
                pbest_pos[i] = pos[i].copy()
                if val < gbest_val:
                    gbest_val = val
                    gbest_pos = pos[i].copy()

        history.append(gbest_val)

    elapsed = time.time() - start_time
    return gbest_pos, gbest_val, history, elapsed


# ==========================================
# 4. RUN BASELINE (ONLY WHEN RUN DIRECTLY)
# ==========================================
if __name__ == "__main__":
    df = load_traffic_data()
    for inter_id in [1, 2]:
        q, s, curr_g, curr_L = get_intersection_data(df, inter_id)
        curr_delay = calculate_delay(curr_g, q, s, L=curr_L, max_c=300.0)

        best_g, best_delay, curve, runtime = run_pso(q, s)
        opt_cycle = np.sum(best_g) + 20.0
        reduction = ((curr_delay - best_delay) / curr_delay) * 100

        print(f"\n--- INTERSECTION {inter_id} RESULTS ---")
        print(f"Existing Green (NB, SB, WB, EB): {curr_g} | Cycle: {np.sum(curr_g)+curr_L:.0f}s")
        print(f"Existing Delay: {curr_delay:.2f} s/veh")
        print(f"PSO Optimal Green (s): {np.round(best_g, 2)} | Cycle: {opt_cycle:.2f}s")
        print(f"PSO Minimized Delay: {best_delay:.2f} s/veh ({reduction:.1f}% reduction)")
        print(f"Computation Time: {runtime:.4f} seconds")
