import os
import time
import numpy as np
import pandas as pd

# Reference global optima provided by team leader for Accuracy Gap
REFERENCE_OPTIMA = {
    1: 57.50625,
    2: 47.27080,
}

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

    q = (sub["through_veh_h"] + sub["left_veh_h"] + sub["right_veh_h"]).values / 3600.0
    lanes = 2 if intersection_id == 1 else 3
    s = np.full(4, (lanes * 1800.0) / 3600.0)

    current_g = sub["green_s"].values
    current_L = (sub["yellow_s"] + sub["all_red_s"]).sum()
    return q, s, current_g, current_L

# ==========================================
# 2. HCM d1 + d2 DELAY FITNESS FUNCTION (FIX #1)
# ==========================================
def evaluate_intersection(g, q, s, L=20.0, min_c=60.0, max_c=180.0):
    """
    HCM d1 + d2 delay calculation:
    - No 0.98 cap and no 5000 oversaturation penalty.
    - Uses min(1.0, X) in d1, and real X in d2.
    - Existing delay: 109.93 s (J1) and 92.60 s (J2).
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

        # Fix #1: min(1, X) in d1, real X in d2
        x_d1 = min(1.0, x_i)
        d1 = (0.5 * C * (1.0 - lambda_i) ** 2) / (1.0 - (x_d1 * lambda_i))
        d2 = 900.0 * 0.25 * (
            (x_i - 1.0)
            + np.sqrt((x_i - 1.0) ** 2 + (4.0 * x_i) / (capacity_i * 3600.0 * 0.25))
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
# 3. SINGLE-OBJECTIVE PSO (40 particles x 100 iters)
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
        raw_pos = pos + vel

        # Fix #6: Set velocity to 0 when hitting 8s or 45s limits
        hit_bounds = (raw_pos <= min_g) | (raw_pos >= max_g)
        vel[hit_bounds] = 0.0
        pos = np.clip(raw_pos, min_g, max_g)

        for i in range(n_particles):
            val = calculate_delay(pos[i], q, s, min_c=min_c, max_c=max_c)
            if val < pbest_val[i]:
                pbest_val[i] = val
                pbest_pos[i] = pos[i].copy()
                if val < gbest_val:
                    gbest_val = val
                    gbest_pos = pos[i].copy()
        history.append(gbest_val)

    # Fix #2: Convergence threshold uses 1.01 instead of 1.001
    threshold = gbest_val * 1.01
    conv_gen = next((idx + 1 for idx, v in enumerate(history) if v <= threshold), n_iters)
    return gbest_pos, gbest_val, history, conv_gen, time.time() - start_time

# ==========================================
# 4. MULTI-OBJECTIVE PSO (40 particles x 300 iters, <= 40 Pareto plans)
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

def compute_normalized_hypervolume(pareto_objs, base_avg, base_worst):
    """
    Fix #4: Divide both objectives by existing-timing values and use ref_point = (1.0, 1.0).
    """
    norm_objs = np.column_stack([
        pareto_objs[:, 0] / base_avg,
        pareto_objs[:, 1] / base_worst,
    ])
    valid = norm_objs[(norm_objs[:, 0] < 1.0) & (norm_objs[:, 1] < 1.0)]
    if len(valid) == 0:
        return 0.0
    sorted_pts = valid[np.argsort(valid[:, 0])]
    hv = 0.0
    prev_y = 1.0
    for x, y in sorted_pts:
        if y < prev_y:
            hv += (1.0 - x) * (prev_y - y)
            prev_y = y
    return float(hv)

def run_mopso(
    q, s, base_avg, base_worst, n_particles=40, n_iters=300, min_g=8.0, max_g=45.0,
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
    hv_history = []

    for _ in range(n_iters):
        leader_indices = np.random.randint(0, len(archive_pos), size=n_particles)
        leaders = archive_pos[leader_indices]
        r1 = np.random.rand(n_particles, dim)
        r2 = np.random.rand(n_particles, dim)

        vel = w * vel + c1 * r1 * (pbest_pos - pos) + c2 * r2 * (leaders - pos)
        raw_pos = pos + vel

        # Fix #6: Set velocity to 0 when hitting 8s or 45s limits
        hit_bounds = (raw_pos <= min_g) | (raw_pos >= max_g)
        vel[hit_bounds] = 0.0
        pos = np.clip(raw_pos, min_g, max_g)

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

        if len(archive_pos) > max_archive:
            sort_a = np.argsort(archive_objs[:, 0])
            idx = np.linspace(0, len(archive_pos) - 1, max_archive, dtype=int)
            archive_pos = archive_pos[sort_a][idx]
            archive_objs = archive_objs[sort_a][idx]

        hv_history.append(compute_normalized_hypervolume(archive_objs, base_avg, base_worst))

    sort_idx = np.argsort(archive_objs[:, 0])
    sorted_pos = archive_pos[sort_idx]
    sorted_objs = archive_objs[sort_idx]
    final_hv = compute_normalized_hypervolume(sorted_objs, base_avg, base_worst)
    return sorted_pos, sorted_objs, final_hv, hv_history, time.time() - start_time

# ==========================================
# 5. RUN 30 RUNS & SAVE ALL CSV FILES (FIX #3 & #5)
# ==========================================
def run_all_and_save(output_dir="results"):
    os.makedirs(output_dir, exist_ok=True)
    df = load_traffic_data()

    for inter_id in [1, 2]:
        q, s, curr_g, curr_L = get_intersection_data(df, inter_id)
        _, _, base_avg, base_worst = evaluate_intersection(curr_g, q, s, L=curr_L, min_c=40.0, max_c=300.0)
        ref_opt = REFERENCE_OPTIMA[inter_id]

        # 30 Runs Single-Objective (40 x 100)
        so_rows, conv_rows = [], []
        for run_idx in range(30):
            bg, bd, hist, c_gen, rt = run_pso(q, s, n_particles=40, n_iters=100, seed=run_idx)
            _, _, raw_avg, raw_worst = evaluate_intersection(bg, q, s)
            red_pct = ((base_avg - raw_avg) / base_avg) * 100.0
            # Fix #3: Accuracy gap compared with 57.50625 (J1) and 47.27080 (J2)
            acc_gap = ((raw_avg - ref_opt) / ref_opt) * 100.0

            so_rows.append({
                "run": run_idx + 1,
                "seed": run_idx,
                "avg_delay_s": round(raw_avg, 5),
                "worst_approach_delay_s": round(raw_worst, 5),
                "reduction_pct": round(red_pct, 2),
                "accuracy_gap_pct": round(acc_gap, 4),
                "convergence_gen": c_gen,
                "runtime_s": round(rt, 4),
                "g_NB": round(bg[0], 2),
                "g_SB": round(bg[1], 2),
                "g_WB": round(bg[2], 2),
                "g_EB": round(bg[3], 2),
                "cycle_s": round(np.sum(bg) + 20.0, 2),
            })
            conv_rows.append(hist)

        pd.DataFrame(so_rows).to_csv(f"{output_dir}/pso_j{inter_id}_30runs.csv", index=False)
        pd.DataFrame(conv_rows, columns=[f"gen_{i+1}" for i in range(100)]).to_csv(
            f"{output_dir}/pso_j{inter_id}_convergence.csv", index=False
        )

        # Fix #5: Save Pareto plans from ALL 30 runs AND multi-objective convergence
        mo_rows, all_pareto_rows, mo_conv_rows = [], [], []
        for run_idx in range(30):
            p_pos, p_objs, hv, hv_hist, mo_rt = run_mopso(
                q, s, base_avg=base_avg, base_worst=base_worst,
                n_particles=40, n_iters=300, max_archive=40, seed=run_idx
            )
            mo_rows.append({
                "run": run_idx + 1,
                "seed": run_idx,
                "min_avg_delay_s": round(float(np.min(p_objs[:, 0])), 5),
                "min_worst_delay_s": round(float(np.min(p_objs[:, 1])), 5),
                "pareto_count": len(p_pos),
                "hypervolume": round(hv, 6),
                "runtime_s": round(mo_rt, 4),
            })
            mo_conv_rows.append(hv_hist)

            for plan_idx in range(len(p_pos)):
                all_pareto_rows.append({
                    "run": run_idx + 1,
                    "plan_id": plan_idx + 1,
                    "avg_delay_s": round(float(p_objs[plan_idx, 0]), 5),
                    "worst_approach_delay_s": round(float(p_objs[plan_idx, 1]), 5),
                    "norm_avg_delay": round(float(p_objs[plan_idx, 0] / base_avg), 6),
                    "norm_worst_delay": round(float(p_objs[plan_idx, 1] / base_worst), 6),
                    "g_NB": round(float(p_pos[plan_idx, 0]), 2),
                    "g_SB": round(float(p_pos[plan_idx, 1]), 2),
                    "g_WB": round(float(p_pos[plan_idx, 2]), 2),
                    "g_EB": round(float(p_pos[plan_idx, 3]), 2),
                    "cycle_s": round(float(np.sum(p_pos[plan_idx]) + 20.0), 2),
                })

        pd.DataFrame(mo_rows).to_csv(f"{output_dir}/mopso_j{inter_id}_30runs.csv", index=False)
        pd.DataFrame(all_pareto_rows).to_csv(f"{output_dir}/mopso_j{inter_id}_pareto_all30.csv", index=False)
        pd.DataFrame(mo_conv_rows, columns=[f"gen_{i+1}" for i in range(300)]).to_csv(
            f"{output_dir}/mopso_j{inter_id}_convergence.csv", index=False
        )

if __name__ == "__main__":
    df = load_traffic_data()
    for j in [1, 2]:
        q, s, cg, cL = get_intersection_data(df, j)
        _, _, b_avg, b_worst = evaluate_intersection(cg, q, s, L=cL, min_c=40.0, max_c=300.0)
        print(f"Junction {j} Existing Delay: {b_avg:.2f} s (Worst: {b_worst:.2f} s)")
    run_all_and_save("results")
    print("Saved all 10 CSV files in ./results/!")
