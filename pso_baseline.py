import os
import time
import numpy as np
import pandas as pd

# ==========================================
# 1. LOAD & CLEAN THE DHAHRAN DATASET
# ==========================================
def load_traffic_data(csv_path="dhahran_traffic_signal_data.csv"):
    if not os.path.exists(csv_path) and os.path.exists("dhahran_traffic_signal_data_9Qhr8V.csv"):
        csv_path = "dhahran_traffic_signal_data_9Qhr8V.csv"
    return pd.read_csv(csv_path).fillna(0)

def get_intersection_data(df, intersection_id):
    sub = df[df["intersection"] == intersection_id].copy()
    order = ["NB", "SB", "WB", "EB"]
    sub["approach"] = pd.Categorical(
        sub["approach"], categories=order, ordered=True
    )
    sub = sub.sort_values("approach")

    # Total arrival flow rate q (veh/s) = (through + left + right) / 3600
    q = (
        sub["through_veh_h"] + sub["left_veh_h"] + sub["right_veh_h"]
    ).values / 3600.0

    # Leader Spec: 2 lanes for Junction 1, 3 lanes for Junction 2 (1,800 veh/h per lane)
    lanes = 2 if intersection_id == 1 else 3
    s = np.full(4, (lanes * 1800.0) / 3600.0)  # 1.0 veh/s for J1, 1.5 veh/s for J2

    # Current field timings
    current_g = sub["green_s"].values
    current_L = (sub["yellow_s"] + sub["all_red_s"]).sum()
    return q, s, current_g, current_L

# ==========================================
# 2. DELAY FITNESS FUNCTION (RETURNS AVG & WORST APPROACH)
# ==========================================
def evaluate_intersection(g, q, s, L=20.0, min_c=60.0, max_c=180.0):
    """
    Returns (penalized_avg_delay, penalized_worst_approach_delay, raw_avg_delay, raw_worst_delay).
    L = 20.0s (5s lost time per phase * 4 phases)
    """
    C = np.sum(g) + L

    penalty = 0.0
    if C < min_c:
        penalty += 1000.0 * (min_c - C) ** 2
    elif C > max_c:
        penalty += 1000.0 * (C - max_c) ** 2

    total_delay_veh_s = 0.0
    approach_delays = []

    for i in range(4):
        lambda_i = g[i] / C
        capacity_i = s[i] * lambda_i
        x_i = q[i] / capacity_i

        if x_i >= 0.98:
            penalty += 5000.0 * (x_i - 0.95) ** 2
            x_eff = 0.98
        else:
            x_eff = x_i

        d1 = (0.5 * C * (1.0 - lambda_i) ** 2) / (1.0 - (x_eff * lambda_i))
        d2 = 900.0 * 0.25 * (
            (x_eff - 1.0)
            + np.sqrt((x_eff - 1.0) ** 2 + (4.0 * x_eff) / (capacity_i * 3600.0 * 0.25))
        )

        d_i = d1 + d2
        approach_delays.append(d_i)
        total_delay_veh_s += d_i * q[i]

    raw_avg = total_delay_veh_s / np.sum(q)
    raw_worst = float(np.max(approach_delays))
    return raw_avg + penalty, raw_worst + penalty, raw_avg, raw_worst

def calculate_delay(g, q, s, L=20.0, min_c=60.0, max_c=180.0):
    pen_avg, _, _, _ = evaluate_intersection(g, q, s, L=L, min_c=min_c, max_c=max_c)
    return pen_avg

# ==========================================
# 3. SINGLE-OBJECTIVE PSO (40 PARTICLES x 100 ITERS = 4,000 EVALS)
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
    dim = 4

    np.random.seed(seed)
    pos = np.random.uniform(min_g, max_g, size=(n_particles, dim))
    vel = np.random.uniform(-5.0, 5.0, size=(n_particles, dim))

    pbest_pos = pos.copy()
    pbest_val = np.array([calculate_delay(p, q, s, min_c=min_c, max_c=max_c) for p in pos])

    gbest_idx = np.argmin(pbest_val)
    gbest_pos = pbest_pos[gbest_idx].copy()
    gbest_val = pbest_val[gbest_idx]

    history = []

    for _ in range(n_iters):
        r1 = np.random.rand(n_particles, dim)
        r2 = np.random.rand(n_particles, dim)

        vel = w * vel + c1 * r1 * (pbest_pos - pos) + c2 * r2 * (gbest_pos - pos)
        pos = np.clip(pos + vel, min_g, max_g)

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
# 4. MULTI-OBJECTIVE PSO / MOPSO (12,000 EVALS)
#    Obj 1: Average Delay | Obj 2: Worst Approach Delay
# ==========================================
def dominates(obj_a, obj_b):
    return (obj_a[0] <= obj_b[0] and obj_a[1] <= obj_b[1]) and (
        obj_a[0] < obj_b[0] or obj_a[1] < obj_b[1]
    )

def get_pareto_front(positions, objectives):
    n = len(positions)
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i != j and dominates(objectives[j], objectives[i]):
                is_pareto[i] = False
                break
    return positions[is_pareto], objectives[is_pareto]

def run_mopso(
    q,
    s,
    n_particles=60,
    n_iters=200,  # 60 * 200 = 12,000 evaluations per run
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
    np.random.seed(seed)
    dim = 4

    pos = np.random.uniform(min_g, max_g, size=(n_particles, dim))
    vel = np.random.uniform(-5.0, 5.0, size=(n_particles, dim))

    def eval_both(g_vec):
        p_avg, p_worst, _, _ = evaluate_intersection(g_vec, q, s, min_c=min_c, max_c=max_c)
        return np.array([p_avg, p_worst])

    objs = np.array([eval_both(p) for p in pos])
    pbest_pos = pos.copy()
    pbest_objs = objs.copy()

    archive_pos, archive_objs = get_pareto_front(pos, objs)

    for _ in range(n_iters):
        # Pick random leaders from current non-dominated Pareto archive
        leader_indices = np.random.randint(0, len(archive_pos), size=n_particles)
        leaders = archive_pos[leader_indices]

        r1 = np.random.rand(n_particles, dim)
        r2 = np.random.rand(n_particles, dim)

        vel = w * vel + c1 * r1 * (pbest_pos - pos) + c2 * r2 * (leaders - pos)
        pos = np.clip(pos + vel, min_g, max_g)
        objs = np.array([eval_both(p) for p in pos])

        # Update pbest
        for i in range(n_particles):
            if dominates(objs[i], pbest_objs[i]):
                pbest_pos[i] = pos[i].copy()
                pbest_objs[i] = objs[i].copy()
            elif not dominates(pbest_objs[i], objs[i]) and np.random.rand() < 0.5:
                pbest_pos[i] = pos[i].copy()
                pbest_objs[i] = objs[i].copy()

        # Update Pareto archive
        comb_pos = np.vstack([archive_pos, pos])
        comb_objs = np.vstack([archive_objs, objs])
        archive_pos, archive_objs = get_pareto_front(comb_pos, comb_objs)

        # Keep archive capped at 100 diverse solutions
        if len(archive_pos) > 100:
            idx = np.random.choice(len(archive_pos), 100, replace=False)
            archive_pos = archive_pos[idx]
            archive_objs = archive_objs[idx]

    # Sort Pareto front by Average Delay ascending
    sort_idx = np.argsort(archive_objs[:, 0])
    elapsed = time.time() - start_time
    return archive_pos[sort_idx], archive_objs[sort_idx], elapsed

# ==========================================
# 5. RUN 30-RUN BENCHMARK WHEN EXECUTED DIRECTLY
# ==========================================
if __name__ == "__main__":
    df = load_traffic_data()
    for inter_id in [1, 2]:
        q, s, curr_g, curr_L = get_intersection_data(df, inter_id)
        _, _, curr_avg, curr_worst = evaluate_intersection(curr_g, q, s, L=curr_L, min_c=40.0, max_c=300.0)

        # 30 Runs Single-Objective (4,000 evals/run)
        so_delays, so_times, so_greens = [], [], []
        for r in range(30):
            bg, bd, _, rt = run_pso(q, s, n_particles=40, n_iters=100, seed=r)
            so_delays.append(bd)
            so_times.append(rt)
            so_greens.append(bg)

        best_idx = int(np.argmin(so_delays))
        print(f"\n================ JUNCTION {inter_id} (30 RUNS) ================")
        print(f"Existing Timing: {curr_g} | Avg Delay: {curr_avg:.2f}s | Worst Approach: {curr_worst:.2f}s")
        print(f"Single-Obj PSO (40x100 = 4,000 evals):")
        print(f"  Best Delay : {np.min(so_delays):.2f} s/veh | Mean: {np.mean(so_delays):.2f} | Std: {np.std(so_delays):.4f}")
        print(f"  Best Green : {np.round(so_greens[best_idx], 2)} | Avg Runtime: {np.mean(so_times):.4f}s")

        # Multi-Objective PSO (60x200 = 12,000 evals)
        p_pos, p_objs, mo_rt = run_mopso(q, s, n_particles=60, n_iters=200, seed=42)
        print(f"Multi-Obj PSO (60x200 = 12,000 evals) -> {len(p_pos)} Pareto solutions in {mo_rt:.4f}s:")
        print(f"  Min Avg Delay endpoint   : Avg={p_objs[0,0]:.2f}s, Worst={p_objs[0,1]:.2f}s, Green={np.round(p_pos[0], 1)}")
        print(f"  Min Worst Delay endpoint : Avg={p_objs[-1,0]:.2f}s, Worst={p_objs[-1,1]:.2f}s, Green={np.round(p_pos[-1], 1)}")
