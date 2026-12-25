import os
import time
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ==========================================
# 1. DATA & FITNESS FUNCTIONS (BUILT-IN)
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

def evaluate_intersection(g, q, s, L=20.0, min_c=60.0, max_c=180.0):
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

def run_pso(
    q, s, n_particles=40, n_iters=100, min_g=8.0, max_g=45.0,
    min_c=60.0, max_c=180.0, w=0.72, c1=1.49, c2=1.49, seed=42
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

    return gbest_pos, gbest_val, history, time.time() - start_time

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
    q, s, n_particles=60, n_iters=200, min_g=8.0, max_g=45.0,
    min_c=60.0, max_c=180.0, w=0.72, c1=1.49, c2=1.49, seed=42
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

        if len(archive_pos) > 100:
            idx = np.random.choice(len(archive_pos), 100, replace=False)
            archive_pos = archive_pos[idx]
            archive_objs = archive_objs[idx]

    sort_idx = np.argsort(archive_objs[:, 0])
    return archive_pos[sort_idx], archive_objs[sort_idx], time.time() - start_time

# ==========================================
# 2. STREAMLIT DASHBOARD UI
# ==========================================
st.set_page_config(page_title="Traffic Signal PSO Optimizer", page_icon="🚦", layout="wide")

st.title("🚦 Evolutionary Traffic Signal Optimization (PSO & MOPSO)")
st.markdown(
    "Unified Team Baseline: **Junction 1 (2 lanes)** & **Junction 2 (3 lanes)** @ 1,800 veh/h/lane | "
    "**8–45s green** | **60–180s cycle** | **5s lost time/phase**."
)

df = load_traffic_data("dhahran_traffic_signal_data.csv")

st.sidebar.header("1. Junction & Team Constraints")
intersection_id = st.sidebar.selectbox("Select Junction", options=[1, 2], index=0)
lanes_info = "2 lanes/approach (3,600 veh/h)" if intersection_id == 1 else "3 lanes/approach (5,400 veh/h)"
st.sidebar.info(f"Junction {intersection_id}: {lanes_info}")

min_g = st.sidebar.slider("Minimum Green Time (s)", min_value=5, max_value=20, value=8)
max_g = st.sidebar.slider("Maximum Green Time (s)", min_value=30, max_value=90, value=45)
min_c, max_c = st.sidebar.slider("Cycle Length Range (s)", min_value=40, max_value=240, value=(60, 180))

st.sidebar.header("2. Single-Obj PSO (4,000 Evals)")
n_particles = st.sidebar.slider("Swarm Size (Particles)", min_value=10, max_value=150, value=40, step=10)
n_iters = st.sidebar.slider("Iterations", min_value=50, max_value=500, value=100, step=25)
w = st.sidebar.slider("Inertia Weight (w)", min_value=0.1, max_value=1.0, value=0.72, step=0.02)
c1 = st.sidebar.slider("Cognitive Weight (c1)", min_value=0.5, max_value=2.5, value=1.49, step=0.05)
c2 = st.sidebar.slider("Social Weight (c2)", min_value=0.5, max_value=2.5, value=1.49, step=0.05)

q, s, curr_g, curr_L = get_intersection_data(df, intersection_id)
_, _, curr_delay, curr_worst = evaluate_intersection(curr_g, q, s, L=curr_L, min_c=40.0, max_c=300.0)
curr_cycle = np.sum(curr_g) + curr_L

best_g, best_delay, curve, runtime = run_pso(
    q, s, n_particles=n_particles, n_iters=n_iters,
    min_g=float(min_g), max_g=float(max_g),
    min_c=float(min_c), max_c=float(max_c),
    w=w, c1=c1, c2=c2,
)
_, _, opt_avg_delay, opt_worst_delay = evaluate_intersection(best_g, q, s, min_c=float(min_c), max_c=float(max_c))
opt_cycle = np.sum(best_g) + 20.0
reduction_pct = ((curr_delay - opt_avg_delay) / curr_delay) * 100.0

def build_intersection_figure(t_sec, green_times, q_rates, s_rates, title_text):
    phase_starts = []
    curr_t = 0.0
    for g_dur in green_times:
        phase_starts.append((curr_t, curr_t + g_dur, curr_t + g_dur + 3.0, curr_t + g_dur + 5.0))
        curr_t += g_dur + 5.0
    total_c = curr_t
    t_mod = t_sec % total_c

    colors, states, queues = [], [], []
    for i in range(4):
        g_start, g_end, y_end, _ = phase_starts[i]
        if g_start <= t_mod < g_end:
            colors.append("#22c55e")
            states.append("GREEN")
            red_dur = total_c - green_times[i]
            elapsed_g = t_mod - g_start
            max_q = q_rates[i] * red_dur
            drain_rate = max(s_rates[i] - q_rates[i], 0.1)
            q_now = max(0.0, max_q - drain_rate * elapsed_g)
        elif g_end <= t_mod < y_end:
            colors.append("#eab308")
            states.append("YELLOW")
            q_now = q_rates[i] * (t_mod - g_end)
        else:
            colors.append("#ef4444")
            states.append("RED")
            time_since_green = (t_mod - g_end) if t_mod >= g_end else (total_c - g_end + t_mod)
            q_now = q_rates[i] * time_since_green
        queues.append(round(q_now, 1))

    fig = go.Figure()
    fig.add_shape(type="rect", x0=-1.5, y0=-6, x1=1.5, y1=6, fillcolor="#334155", line_width=0)
    fig.add_shape(type="rect", x0=-6, y0=-1.5, x1=6, y1=1.5, fillcolor="#334155", line_width=0)
    for line_args in [
        dict(x0=0, y0=-6, x1=0, y1=-1.5), dict(x0=0, y0=1.5, x1=0, y1=6),
        dict(x0=-6, y0=0, x1=-1.5, y1=0), dict(x0=1.5, y0=0, x1=6, y1=0),
    ]:
        fig.add_shape(type="line", **line_args, line=dict(color="white", width=2, dash="dash"))

    light_coords = [(-0.75, -1.9), (0.75, 1.9), (1.9, -0.75), (-1.9, 0.75)]
    label_coords = [(-0.75, -4.5), (0.75, 4.5), (4.5, -0.75), (-4.5, 0.75)]
    names = ["NB", "SB", "WB", "EB"]

    for i in range(4):
        lx, ly = light_coords[i]
        tx, ty = label_coords[i]
        fig.add_trace(go.Scatter(
            x=[lx], y=[ly], mode="markers+text",
            marker=dict(size=26, color=colors[i], line=dict(color="white", width=2)),
            text=[names[i]], textposition="middle center",
            textfont=dict(color="white", size=10, family="Arial Black"), showlegend=False,
        ))
        fig.add_annotation(
            x=tx, y=ty,
            text=f"<b>{names[i]} ({states[i]})</b><br>Queue: {queues[i]:.0f} cars<br>Green: {green_times[i]:.1f}s",
            showarrow=False, font=dict(color="white", size=11),
            bgcolor="rgba(15, 23, 42, 0.8)", bordercolor=colors[i], borderwidth=2, borderpad=4,
        )

    for i in range(4):
        n_dots = min(int(queues[i]), 18)
        if n_dots > 0:
            offsets = np.linspace(2.3, 5.5, n_dots)
            if i == 0:
                cx, cy = np.full(n_dots, -0.75), -offsets
            elif i == 1:
                cx, cy = np.full(n_dots, 0.75), offsets
            elif i == 2:
                cx, cy = offsets, np.full(n_dots, -0.75)
            else:
                cx, cy = -offsets, np.full(n_dots, 0.75)
            fig.add_trace(go.Scatter(
                x=cx, y=cy, mode="markers",
                marker=dict(size=9, color="#38bdf8", symbol="square"), showlegend=False,
            ))

    fig.update_layout(
        title=f"{title_text} — Time: {t_mod:.0f}s / {total_c:.0f}s",
        xaxis=dict(range=[-6, 6], visible=False),
        yaxis=dict(range=[-6, 6], visible=False, scaleanchor="x"),
        height=440, margin=dict(l=10, r=10, t=45, b=10), plot_bgcolor="#1e293b",
    )
    return fig

tab_sim, tab1, tab2, tab3, tab4 = st.tabs([
    "🚦 Live Simulation",
    "📊 Single-Objective Results",
    "📈 30-Run Benchmark & Convergence",
    "⚖️ Multi-Objective (12,000 Evals)",
    "📁 Raw Dataset",
])

with tab_sim:
    st.subheader("Side-by-Side Traffic Signal & Queue Simulation")
    sim_col1, sim_col2 = st.columns([3, 1])
    max_sim_time = int(max(curr_cycle, opt_cycle))
    with sim_col1:
        sim_time = st.slider("Cycle Clock (Seconds)", min_value=0, max_value=max_sim_time, value=15, step=1)
    with sim_col2:
        st.write("")
        play_btn = st.button("▶️ Auto-Play 1 Full Cycle")

    left_chart, right_chart = st.columns(2)
    left_ph, right_ph = left_chart.empty(), right_chart.empty()

    if play_btn:
        for step_idx, t_step in enumerate(range(0, max_sim_time + 1, 3)):
            left_ph.plotly_chart(
                build_intersection_figure(t_step, curr_g, q, s, f"Existing ({curr_delay:.1f}s avg delay)"),
                width="stretch",
                key=f"sim_left_play_{step_idx}",
            )
            right_ph.plotly_chart(
                build_intersection_figure(t_step, best_g, q, s, f"PSO Optimized ({opt_avg_delay:.1f}s avg delay)"),
                width="stretch",
                key=f"sim_right_play_{step_idx}",
            )
            time.sleep(0.15)
    else:
        left_ph.plotly_chart(
            build_intersection_figure(sim_time, curr_g, q, s, f"Existing ({curr_delay:.1f}s avg delay)"),
            width="stretch",
            key="sim_left_static",
        )
        right_ph.plotly_chart(
            build_intersection_figure(sim_time, best_g, q, s, f"PSO Optimized ({opt_avg_delay:.1f}s avg delay)"),
            width="stretch",
            key="sim_right_static",
        )

with tab1:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Existing Avg Delay", f"{curr_delay:.2f} s/veh", f"Worst: {curr_worst:.1f}s", delta_color="off")
    col2.metric("PSO Avg Delay", f"{opt_avg_delay:.2f} s/veh", f"-{reduction_pct:.1f}% delay")
    col3.metric("PSO Worst Approach", f"{opt_worst_delay:.2f} s/veh", f"Cycle: {opt_cycle:.1f}s", delta_color="off")
    col4.metric("Runtime", f"{runtime:.4f} s", f"{n_particles * n_iters:,} evals", delta_color="off")

    phases = ["North Bound (NB)", "South Bound (SB)", "West Bound (WB)", "East Bound (EB)"]
    comp_df = pd.DataFrame({
        "Approach": phases * 2,
        "Green Time (s)": np.concatenate([curr_g, np.round(best_g, 2)]),
        "Plan": ["Existing Field Timing"] * 4 + ["PSO Optimized Timing"] * 4,
    })
    fig_bar = px.bar(
        comp_df, x="Approach", y="Green Time (s)", color="Plan", barmode="group",
        text_auto=True, color_discrete_sequence=["#94a3b8", "#10b981"],
    )
    st.plotly_chart(fig_bar, width="stretch", key="bar_green_split")

with tab2:
    st.subheader("Single-Objective Convergence Curve (4,000 Evaluations)")
    conv_df = pd.DataFrame({"Iteration": np.arange(1, len(curve) + 1), "Best Average Delay (s/veh)": curve})
    st.plotly_chart(
        px.line(conv_df, x="Iteration", y="Best Average Delay (s/veh)"),
        width="stretch",
        key="line_convergence",
    )

    st.subheader("Official Team Benchmark: 30 Independent Runs")
    if st.button("Run 30-Trial Statistical Benchmark (Single-Objective)"):
        delays_30, worst_30, times_30 = [], [], []
        for seed in range(30):
            bg, _, _, t_val = run_pso(
                q, s, n_particles=n_particles, n_iters=n_iters,
                min_g=float(min_g), max_g=float(max_g),
                min_c=float(min_c), max_c=float(max_c),
                w=w, c1=c1, c2=c2, seed=seed,
            )
            _, _, r_avg, r_worst = evaluate_intersection(bg, q, s, min_c=float(min_c), max_c=float(max_c))
            delays_30.append(r_avg)
            worst_30.append(r_worst)
            times_30.append(t_val)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Best Avg Delay (30 Runs)", f"{np.min(delays_30):.2f} s/veh")
        m2.metric("Mean ± Std Delay", f"{np.mean(delays_30):.2f} ± {np.std(delays_30):.3f}")
        m3.metric("Mean Worst Approach", f"{np.mean(worst_30):.2f} s/veh")
        m4.metric("Mean Runtime / Run", f"{np.mean(times_30):.4f} s")

with tab3:
    st.subheader("Multi-Objective PSO (MOPSO): Average Delay vs. Worst Approach Delay")
    st.markdown(
        "Standardized to **12,000 evaluations per run** (`60 particles × 200 iterations`), "
        "simultaneously minimizing **Average Intersection Delay** and the **Worst Approach's Delay**."
    )

    col_mo1, col_mo2 = st.columns(2)
    with col_mo1:
        run_mo_btn = st.button("Run Single MOPSO (12,000 Evals) & Plot Pareto Front")
    with col_mo2:
        run_mo30_btn = st.button("Run 30-Trial MOPSO Statistical Benchmark")

    if run_mo_btn:
        p_pos, p_objs, mo_rt = run_mopso(
            q, s, n_particles=60, n_iters=200,
            min_g=float(min_g), max_g=float(max_g),
            min_c=float(min_c), max_c=float(max_c),
            w=w, c1=c1, c2=c2, seed=42,
        )
        pareto_df = pd.DataFrame({
            "Average Delay (s/veh)": np.round(p_objs[:, 0], 2),
            "Worst Approach Delay (s/veh)": np.round(p_objs[:, 1], 2),
            "Green Split [NB, SB, WB, EB]": [str(np.round(g, 1).tolist()) for g in p_pos],
            "Cycle Length (s)": [round(np.sum(g) + 20.0, 1) for g in p_pos],
        })
        fig_pareto = px.scatter(
            pareto_df,
            x="Average Delay (s/veh)",
            y="Worst Approach Delay (s/veh)",
            hover_data=["Green Split [NB, SB, WB, EB]", "Cycle Length (s)"],
            title=f"MOPSO Pareto Front ({len(pareto_df)} Non-Dominated Solutions in {mo_rt:.2f}s)",
        )
        fig_pareto.update_traces(marker=dict(size=11, color="#10b981"))
        st.plotly_chart(fig_pareto, width="stretch", key="scatter_pareto")
        st.dataframe(pareto_df, width="stretch")

    if run_mo30_btn:
        best_avgs, best_worsts, pareto_counts, mo_times = [], [], [], []
        for seed in range(30):
            p_pos, p_objs, mo_rt = run_mopso(
                q, s, n_particles=60, n_iters=200,
                min_g=float(min_g), max_g=float(max_g),
                min_c=float(min_c), max_c=float(max_c),
                w=w, c1=c1, c2=c2, seed=seed,
            )
            best_avgs.append(np.min(p_objs[:, 0]))
            best_worsts.append(np.min(p_objs[:, 1]))
            pareto_counts.append(len(p_pos))
            mo_times.append(mo_rt)

        c1_mo, c2_mo, c3_mo, c4_mo = st.columns(4)
        c1_mo.metric("Best Avg Delay (30 Runs)", f"{np.mean(best_avgs):.2f} ± {np.std(best_avgs):.2f}s")
        c2_mo.metric("Best Worst-Lane (30 Runs)", f"{np.mean(best_worsts):.2f} ± {np.std(best_worsts):.2f}s")
        c3_mo.metric("Avg Pareto Solutions", f"{np.mean(pareto_counts):.1f}")
        c4_mo.metric("Mean Runtime / Run", f"{np.mean(mo_times):.3f}s")

with tab4:
    st.subheader(f"Dhahran Field Data — Junction {intersection_id}")
    st.dataframe(df[df["intersection"] == intersection_id], width="stretch")
