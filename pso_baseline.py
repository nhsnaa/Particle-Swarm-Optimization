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
    sub["approach"] = pd.Categorical(sub["approach"], categories=order, ordered=True)
    sub = sub.sort_values("approach")

    # Rule 1: Add left + through + right for each approach, blanks as 0
    q = (sub["through_veh_h"] + sub["left_veh_h"] + sub["right_veh_h"]).values / 3600.0

    # Rule 4: 2 lanes for J1 (3,600 veh/h), 3 lanes for J2 (5,400 veh/h)
    lanes = 2 if intersection_id == 1 else 3
    s = np.full(4, (lanes * 1800.0) / 3600.0)

    # Rule 6: Original existing timing as baseline (unadjusted)
    current_g = sub["green_s"].values
    current_L = (sub["yellow_s"] + sub["all_red_s"]).sum()
    return q, s, current_g, current_L

# ==========================================
# 2. HCM d1 + d2 DELAY FITNESS FUNCTION
# ==========================================
def evaluate_intersection(g, q, s, L=20.0, min_c=60.0, max_c=180.0):
    """
    HCM d1 + d2 delay calculation.
    Rule 5: Cycle = sum of greens + 20s, must be 60 to 180s.
    Returns (pen_avg, pen_worst, raw_avg, raw_worst).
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
# 3. SINGLE-OBJECTIVE PSO (40 particles x 100 iters = 4,000 evals)
# ==========================================
def run_pso(
    q, s, n_particles=40, n_iters=100, min_g=8.0, max_g=45.0,
    min_c=60.0, max_c=180.0, w=0.7, c1=1.5, c2=1.5, seed=42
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
        pos = np.clip(pos + vel, min_g, max_g)  # Rule 11: bring back within limits

        for i in range(n_particles):
            val = calculate_delay(pos[i], q, s, min_c=min_c, max_c=max_c)
            if val < pbest_val[i]:
                pbest_val[i] = val
                pbest_pos[i] = pos[i].copy()
                if val < gbest_val:
                    gbest_val = val
                    gbest_pos = pos[i].copy()
        history.append(gbest_val)

    # Convergence generation: first iteration within 0.1% of final best
    threshold = gbest_val * 1.001
    conv_gen = next((idx + 1 for idx, v in enumerate(history) if v <= threshold), n_iters)
    return gbest_pos, gbest_val, history, conv_gen, time.time() - start_time

# ==========================================
# 4. MULTI-OBJECTIVE PSO (40 particles x 300 iters = 12,000 evals, <= 40 Pareto plans)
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

def compute_hypervolume_2d(pareto_objs, ref_point=(150.0, 200.0)):
    """Computes exact 2D dominated hypervolume relative to reference point."""
    valid = pareto_objs[
        (pareto_objs[:, 0] < ref_point[0]) & (pareto_objs[:, 1] < ref_point[1])
    ]
    if len(valid) == 0:
        return 0.0
    sorted_pts = valid[np.argsort(valid[:, 0])]
    hv = 0.0
    prev_y = ref_point[1]
    for x, y in sorted_pts:
        if y < prev_y:
            hv += (ref_point[0] - x) * (prev_y - y)
            prev_y = y
    return float(hv)

def run_mopso(
    q, s, n_particles=40, n_iters=300, min_g=8.0, max_g=45.0,
    min_c=60.0, max_c=180.0, w=0.7, c1=1.5, c2=1.5, max_archive=40, seed=42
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
        leader_indices = np.random.randint(0, len(archive_pos), size=n_particles)
        leaders = archive_pos[leader_indices]
        r1 = np.random.rand(n_particles, dim)
        r2 = np.random.rand(n_particles, dim)

        vel = w * vel + c1 * r1 * (pbest_pos - pos) + c2 * r2 * (leaders - pos)
        pos = np.clip(pos + vel, min_g, max_g)
        objs = np.array([eval_both(p) for p in pos])

        for i in range(n_particles):
            if dominates(objs[i], pbest_objs[i]):
                pbest_pos[i] = pos[i].copy()
                pbest_objs[i] = objs[i].copy()
            elif not dominates(pbest_objs[i], objs[i]) and np.random.rand() < 0.5:
                pbest_pos[i] = pos[i].copy()
                pbest_objs[i] = objs[i].copy()

        comb_pos = np.vstack([archive_pos, pos])
        comb_objs = np.vstack([archive_objs, objs])
        archive_pos, archive_objs = get_pareto_front(comb_pos, comb_objs)

        # Rule 8: Keep up to 40 Pareto plans
        if len(archive_pos) > max_archive:
            idx = np.linspace(0, len(archive_pos) - 1, max_archive, dtype=int)
            archive_pos = archive_pos[np.argsort(archive_objs[:, 0])][idx]
            archive_objs = archive_objs[np.argsort(archive_objs[:, 0])][idx]

    sort_idx = np.argsort(archive_objs[:, 0])
    sorted_pos = archive_pos[sort_idx]
    sorted_objs = archive_objs[sort_idx]
    hv = compute_hypervolume_2d(sorted_objs)
    return sorted_pos, sorted_objs, hv, time.time() - start_time

# ==========================================
# 5. RUN 30 RUNS & SAVE CSV FILES (RULE 9, 12, 13)
# ==========================================
def run_all_and_save(output_dir="results"):
    os.makedirs(output_dir, exist_ok=True)
    df = load_traffic_data()

    for inter_id in [1, 2]:
        q, s, curr_g, curr_L = get_intersection_data(df, inter_id)
        _, _, base_avg, base_worst = evaluate_intersection(curr_g, q, s, L=curr_L, min_c=40.0, max_c=300.0)

        # 30 Runs Single-Objective (40 x 100)
        so_rows, conv_rows = [], []
        for run_idx in range(30):
            bg, bd, hist, c_gen, rt = run_pso(q, s, n_particles=40, n_iters=100, seed=run_idx)
            _, _, raw_avg, raw_worst = evaluate_intersection(bg, q, s)
            red_pct = ((base_avg - raw_avg) / base_avg) * 100.0
            so_rows.append({
                "run": run_idx + 1,
                "seed": run_idx,
                "avg_delay_s": round(raw_avg, 4),
                "worst_approach_delay_s": round(raw_worst, 4),
                "reduction_pct": round(red_pct, 2),
                "convergence_gen": c_gen,
                "runtime_s": round(rt, 4),
                "g_NB": round(bg[0], 2),
                "g_SB": round(bg[1], 2),
                "g_WB": round(bg[2], 2),
                "g_EB": round(bg[3], 2),
                "cycle_s": round(np.sum(bg) + 20.0, 2),
            })
            conv_rows.append(hist)

        so_df = pd.DataFrame(so_rows)
        best_overall = so_df["avg_delay_s"].min()
        so_df["accuracy_gap_pct"] = ((so_df["avg_delay_s"] - best_overall) / best_overall * 100.0).round(4)
        so_df.to_csv(f"{output_dir}/pso_j{inter_id}_30runs.csv", index=False)

        conv_df = pd.DataFrame(conv_rows, columns=[f"gen_{i+1}" for i in range(100)])
        conv_df.to_csv(f"{output_dir}/pso_j{inter_id}_convergence.csv", index=False)

        # 30 Runs Multi-Objective (40 x 300, max 40 Pareto plans)
        mo_rows = []
        best_pareto_df = None
        best_hv = -1.0
        for run_idx in range(30):
            p_pos, p_objs, hv, mo_rt = run_mopso(q, s, n_particles=40, n_iters=300, max_archive=40, seed=run_idx)
            mo_rows.append({
                "run": run_idx + 1,
                "seed": run_idx,
                "min_avg_delay_s": round(float(np.min(p_objs[:, 0])), 4),
                "min_worst_delay_s": round(float(np.min(p_objs[:, 1])), 4),
                "pareto_count": len(p_pos),
                "hypervolume": round(hv, 2),
                "runtime_s": round(mo_rt, 4),
            })
            if hv > best_hv:
                best_hv = hv
                best_pareto_df = pd.DataFrame({
                    "avg_delay_s": np.round(p_objs[:, 0], 4),
                    "worst_approach_delay_s": np.round(p_objs[:, 1], 4),
                    "g_NB": np.round(p_pos[:, 0], 2),
                    "g_SB": np.round(p_pos[:, 1], 2),
                    "g_WB": np.round(p_pos[:, 2], 2),
                    "g_EB": np.round(p_pos[:, 3], 2),
                    "cycle_s": np.round(np.sum(p_pos, axis=1) + 20.0, 2),
                })

        pd.DataFrame(mo_rows).to_csv(f"{output_dir}/mopso_j{inter_id}_30runs.csv", index=False)
        best_pareto_df.to_csv(f"{output_dir}/mopso_j{inter_id}_pareto.csv", index=False)

if __name__ == "__main__":
    run_all_and_save()
    print("All 30-run, convergence, and Pareto CSV files saved to ./results/!")
