import time
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from pso_baseline import calculate_delay, get_intersection_data, load_traffic_data, run_pso

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Traffic Signal PSO Optimizer",
    page_icon="🚦",
    layout="wide",
)

st.title("🚦 Evolutionary Traffic Signal Optimization (PSO)")
st.markdown(
    "Optimizing 4-phase green signal timings on the **Dhahran Intersection Dataset** "
    "to minimize average vehicle delay ($d$)."
)

df = load_traffic_data("dhahran_traffic_signal_data.csv")

# ==========================================
# SIDEBAR: CONSTRAINTS & PSO PARAMETERS
# ==========================================
st.sidebar.header("1. Intersection & Constraints")
intersection_id = st.sidebar.selectbox("Select Intersection", options=[1, 2], index=0)

st.sidebar.caption("Team Baseline: Min=8s, Max=45s, Cycle=60–180s")
min_g = st.sidebar.slider("Minimum Green Time (s)", min_value=5, max_value=20, value=8)
max_g = st.sidebar.slider("Maximum Green Time (s)", min_value=30, max_value=90, value=45)
min_c, max_c = st.sidebar.slider(
    "Allowed Cycle Length Range (s)", min_value=40, max_value=240, value=(60, 180)
)

st.sidebar.header("2. PSO Hyperparameters")
n_particles = st.sidebar.slider("Swarm Size (Particles)", min_value=10, max_value=150, value=40, step=10)
n_iters = st.sidebar.slider("Iterations (Generations)", min_value=50, max_value=500, value=100, step=25)
w = st.sidebar.slider("Inertia Weight (w)", min_value=0.1, max_value=1.0, value=0.72, step=0.02)
c1 = st.sidebar.slider("Cognitive Weight (c1)", min_value=0.5, max_value=2.5, value=1.49, step=0.05)
c2 = st.sidebar.slider("Social Weight (c2)", min_value=0.5, max_value=2.5, value=1.49, step=0.05)

# Fetch intersection flows & existing field timings
q, s, curr_g, curr_L = get_intersection_data(df, intersection_id)
curr_delay = calculate_delay(curr_g, q, s, L=curr_L, min_c=40.0, max_c=300.0)
curr_cycle = np.sum(curr_g) + curr_L

# Run Single-Objective PSO
best_g, best_delay, curve, runtime = run_pso(
    q,
    s,
    n_particles=n_particles,
    n_iters=n_iters,
    min_g=float(min_g),
    max_g=float(max_g),
    min_c=float(min_c),
    max_c=float(max_c),
    w=w,
    c1=c1,
    c2=c2,
)
opt_cycle = np.sum(best_g) + 20.0
reduction_pct = ((curr_delay - best_delay) / curr_delay) * 100.0

# ==========================================
# HELPER: INTERSECTION SIMULATION FIGURE
# ==========================================
def build_intersection_figure(t_sec, green_times, q_rates, s_rates, title_text):
    """Draws a 4-way intersection at second t_sec showing signal colors & vehicle queues."""
    # Phase timeline: each phase has green_times[i] + 3s yellow + 2s all-red
    phase_starts = []
    curr_t = 0.0
    for g_dur in green_times:
        phase_starts.append((curr_t, curr_t + g_dur, curr_t + g_dur + 3.0, curr_t + g_dur + 5.0))
        curr_t += g_dur + 5.0
    total_c = curr_t
    t_mod = t_sec % total_c

    colors = []
    states = []
    queues = []
    for i in range(4):
        g_start, g_end, y_end, r_end = phase_starts[i]
        if g_start <= t_mod < g_end:
            colors.append("#22c55e")  # Green
            states.append("GREEN")
            # Queue drains during green
            red_dur = total_c - green_times[i]
            elapsed_g = t_mod - g_start
            max_q = q_rates[i] * red_dur
            drain_rate = max(s_rates[i] - q_rates[i], 0.1)
            q_now = max(0.0, max_q - drain_rate * elapsed_g)
        elif g_end <= t_mod < y_end:
            colors.append("#eab308")  # Yellow
            states.append("YELLOW")
            q_now = q_rates[i] * (t_mod - g_end)
        else:
            colors.append("#ef4444")  # Red
            states.append("RED")
            time_since_green = (t_mod - g_end) if t_mod >= g_end else (total_c - g_end + t_mod)
            q_now = q_rates[i] * time_since_green
        queues.append(round(q_now, 1))

    fig = go.Figure()

    # Draw Asphalt Roads (Cross shape)
    fig.add_shape(type="rect", x0=-1.5, y0=-6, x1=1.5, y1=6, fillcolor="#334155", line_width=0)
    fig.add_shape(type="rect", x0=-6, y0=-1.5, x1=6, y1=1.5, fillcolor="#334155", line_width=0)
    # Dashed lane dividers
    fig.add_shape(type="line", x0=0, y0=-6, x1=0, y1=-1.5, line=dict(color="white", width=2, dash="dash"))
    fig.add_shape(type="line", x0=0, y0=1.5, x1=0, y1=6, line=dict(color="white", width=2, dash="dash"))
    fig.add_shape(type="line", x0=-6, y0=0, x1=-1.5, y1=0, line=dict(color="white", width=2, dash="dash"))
    fig.add_shape(type="line", x0=1.5, y0=0, x1=6, y1=0, line=dict(color="white", width=2, dash="dash"))

    # Approach coordinates: [NB (bottom coming up), SB (top coming down), WB (right coming left), EB (left coming right)]
    light_coords = [(-0.75, -1.9), (0.75, 1.9), (1.9, -0.75), (-1.9, 0.75)]
    label_coords = [(-0.75, -4.5), (0.75, 4.5), (4.5, -0.75), (-4.5, 0.75)]
    names = ["NB", "SB", "WB", "EB"]

    # Draw Traffic Signal Bulbs & Queue Labels
    for i in range(4):
        lx, ly = light_coords[i]
        tx, ty = label_coords[i]
        fig.add_trace(go.Scatter(
            x=[lx], y=[ly],
            mode="markers+text",
            marker=dict(size=26, color=colors[i], line=dict(color="white", width=2)),
            text=[names[i]],
            textposition="middle center",
            textfont=dict(color="white", size=10, family="Arial Black"),
            showlegend=False,
        ))
        fig.add_annotation(
            x=tx, y=ty,
            text=f"<b>{names[i]} ({states[i]})</b><br>Queue: {queues[i]:.0f} cars<br>Green: {green_times[i]:.1f}s",
            showarrow=False,
            font=dict(color="white", size=11),
            bgcolor="rgba(15, 23, 42, 0.8)",
            bordercolor=colors[i],
            borderwidth=2,
            borderpad=4,
        )

    # Draw Waiting Cars as dots along each approach
    for i in range(4):
        n_dots = min(int(queues[i]), 18)
        if n_dots > 0:
            offsets = np.linspace(2.3, 5.5, n_dots)
            if i == 0:    # NB (bottom)
                cx, cy = np.full(n_dots, -0.75), -offsets
            elif i == 1:  # SB (top)
                cx, cy = np.full(n_dots, 0.75), offsets
            elif i == 2:  # WB (right)
                cx, cy = offsets, np.full(n_dots, -0.75)
            else:         # EB (left)
                cx, cy = -offsets, np.full(n_dots, 0.75)

            fig.add_trace(go.Scatter(
                x=cx, y=cy,
                mode="markers",
                marker=dict(size=9, color="#38bdf8", symbol="square"),
                showlegend=False,
            ))

    fig.update_layout(
        title=f"{title_text} — Time: {t_mod:.0f}s / {total_c:.0f}s",
        xaxis=dict(range=[-6, 6], visible=False),
        yaxis=dict(range=[-6, 6], visible=False, scaleanchor="x"),
        height=440,
        margin=dict(l=10, r=10, t=45, b=10),
        plot_bgcolor="#1e293b",
    )
    return fig

# ==========================================
# DASHBOARD TABS (RUBRIC ALIGNED)
# ==========================================
tab_sim, tab1, tab2, tab3, tab4 = st.tabs([
    "🚦 Live Intersection Simulation",
    "📊 Optimization Results",
    "📈 Performance & Convergence",
    "⚖️ Multi-Objective Trade-Off (Step 4)",
    "📁 Raw Dataset",
])

# --- TAB 0: LIVE 4-WAY INTERSECTION SIMULATION ---
with tab_sim:
    st.subheader("Side-by-Side Traffic Signal & Queue Simulation")
    st.markdown(
        "Compare how vehicle queues build up and clear under the **Existing Field Timing** "
        "versus your **PSO Optimized Timing** across a full signal cycle."
    )

    sim_col1, sim_col2 = st.columns([3, 1])
    max_sim_time = int(max(curr_cycle, opt_cycle))
    with sim_col1:
        sim_time = st.slider("Cycle Clock (Seconds)", min_value=0, max_value=max_sim_time, value=15, step=1)
    with sim_col2:
        st.write("")
        play_btn = st.button("▶️ Auto-Play 1 Full Cycle")

    left_chart, right_chart = st.columns(2)
    left_placeholder = left_chart.empty()
    right_placeholder = right_chart.empty()

    if play_btn:
        for t_step in range(0, max_sim_time + 1, 3):
            left_placeholder.plotly_chart(
                build_intersection_figure(t_step, curr_g, q, s, f"Existing Timing ({curr_delay:.1f}s delay)"),
                use_container_width=True,
            )
            right_placeholder.plotly_chart(
                build_intersection_figure(t_step, best_g, q, s, f"PSO Optimized ({best_delay:.1f}s delay)"),
                use_container_width=True,
            )
            time.sleep(0.15)
    else:
        left_placeholder.plotly_chart(
            build_intersection_figure(sim_time, curr_g, q, s, f"Existing Timing ({curr_delay:.1f}s delay)"),
            use_container_width=True,
        )
        right_placeholder.plotly_chart(
            build_intersection_figure(sim_time, best_g, q, s, f"PSO Optimized ({best_delay:.1f}s delay)"),
            use_container_width=True,
        )

# --- TAB 1: SINGLE-OBJECTIVE RESULTS ---
with tab1:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Existing Field Delay", f"{curr_delay:.2f} s/veh", f"Cycle: {curr_cycle:.0f}s", delta_color="off")
    col2.metric("PSO Optimized Delay", f"{best_delay:.2f} s/veh", f"-{reduction_pct:.1f}% delay")
    col3.metric("Optimized Cycle Length", f"{opt_cycle:.1f} s", f"Bounds: {min_c}–{max_c}s", delta_color="off")
    col4.metric("Execution Time", f"{runtime:.4f} s", f"{n_particles} particles × {n_iters} iters", delta_color="off")

    st.subheader("Green Light Split Comparison (Seconds per Phase)")
    phases = ["North Bound (NB)", "South Bound (SB)", "West Bound (WB)", "East Bound (EB)"]
    comp_df = pd.DataFrame({
        "Approach": phases * 2,
        "Green Time (s)": np.concatenate([curr_g, np.round(best_g, 2)]),
        "Plan": ["Existing Field Timing"] * 4 + ["PSO Optimized Timing"] * 4,
    })

    fig_bar = px.bar(
        comp_df,
        x="Approach",
        y="Green Time (s)",
        color="Plan",
        barmode="group",
        text_auto=True,
        color_discrete_sequence=["#94a3b8", "#10b981"],
    )
    fig_bar.update_layout(yaxis_title="Green Duration (seconds)", xaxis_title="")
    st.plotly_chart(fig_bar, use_container_width=True)

# --- TAB 2: CONVERGENCE & PERFORMANCE ANALYSIS ---
with tab2:
    st.subheader("PSO Convergence Curve")
    conv_df = pd.DataFrame({
        "Iteration": np.arange(1, len(curve) + 1),
        "Best Average Delay (s/veh)": curve,
    })
    fig_conv = px.line(
        conv_df,
        x="Iteration",
        y="Best Average Delay (s/veh)",
        markers=False,
        color_discrete_sequence=["#2563eb"],
    )
    fig_conv.update_layout(yaxis_title="Fitness: Average Delay (s/veh)")
    st.plotly_chart(fig_conv, use_container_width=True)

    if st.button("Run 10-Trial Stability & Accuracy Benchmark"):
        results_list = []
        times_list = []
        for seed in range(10):
            _, d_val, _, t_val = run_pso(
                q, s, n_particles=n_particles, n_iters=n_iters,
                min_g=float(min_g), max_g=float(max_g),
                min_c=float(min_c), max_c=float(max_c),
                w=w, c1=c1, c2=c2, seed=seed
            )
            results_list.append(d_val)
            times_list.append(t_val)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Best Delay (10 Runs)", f"{np.min(results_list):.2f} s/veh")
        m2.metric("Mean Delay", f"{np.mean(results_list):.2f} s/veh")
        m3.metric("Std Deviation", f"{np.std(results_list):.4f}")
        m4.metric("Avg Runtime", f"{np.mean(times_list):.4f} s")

# --- TAB 3: MULTI-OBJECTIVE EXTENSION (DELAY VS. STOPS/EMISSIONS) ---
with tab3:
    st.subheader("Extended Analysis: Average Delay vs. Total Vehicle Stops (Pareto Front)")
    st.markdown(
        "Balancing **Objective 1 (Minimize Average Delay)** against "
        "**Objective 2 (Minimize Total Vehicle Stops / Idle Emissions)** across varying trade-off weights."
    )

    def calculate_stops(g, q, s, L=20.0):
        C = np.sum(g) + L
        total_stops = 0.0
        for i in range(4):
            lam = g[i] / C
            cap = s[i] * lam
            x = min(q[i] / cap, 0.98)
            h_i = 0.9 * ((1.0 - lam) / (1.0 - (x * lam))) * (q[i] * 3600.0)
            total_stops += h_i
        return total_stops

    if st.button("Generate Pareto Trade-Off Curve"):
        weights = np.linspace(0.0, 1.0, 15)
        pareto_points = []

        for alpha in weights:
            np.random.seed(42)
            pos = np.random.uniform(min_g, max_g, size=(n_particles, 4))
            vel = np.random.uniform(-4.0, 4.0, size=(n_particles, 4))
            pbest_pos = pos.copy()

            def weighted_obj(g_vec):
                d_val = calculate_delay(g_vec, q, s, min_c=min_c, max_c=max_c)
                st_val = calculate_stops(g_vec, q, s)
                return alpha * (d_val / 60.0) + (1.0 - alpha) * (st_val / 2500.0)

            pbest_val = np.array([weighted_obj(p) for p in pos])
            gbest_pos = pbest_pos[np.argmin(pbest_val)].copy()
            gbest_val = np.min(pbest_val)

            for _ in range(n_iters):
                r1, r2 = np.random.rand(n_particles, 4), np.random.rand(n_particles, 4)
                vel = 0.72 * vel + 1.49 * r1 * (pbest_pos - pos) + 1.49 * r2 * (gbest_pos - pos)
                pos = np.clip(pos + vel, min_g, max_g)
                for i in range(n_particles):
                    val = weighted_obj(pos[i])
                    if val < pbest_val[i]:
                        pbest_val[i] = val
                        pbest_pos[i] = pos[i].copy()
                        if val < gbest_val:
                            gbest_val = val
                            gbest_pos = pos[i].copy()

            pareto_points.append({
                "Delay Weight (alpha)": round(alpha, 2),
                "Average Delay (s/veh)": round(calculate_delay(gbest_pos, q, s, min_c=min_c, max_c=max_c), 2),
                "Total Stops (veh/hr)": round(calculate_stops(gbest_pos, q, s), 1),
                "Green Split (NB, SB, WB, EB)": str(np.round(gbest_pos, 1).tolist()),
            })

        pareto_df = pd.DataFrame(pareto_points)
        fig_pareto = px.scatter(
            pareto_df,
            x="Average Delay (s/veh)",
            y="Total Stops (veh/hr)",
            color="Delay Weight (alpha)",
            hover_data=["Green Split (NB, SB, WB, EB)"],
        )
        fig_pareto.update_traces(marker=dict(size=11))
        st.plotly_chart(fig_pareto, use_container_width=True)
        st.dataframe(pareto_df, use_container_width=True)

# --- TAB 4: DATASET VIEW ---
with tab4:
    st.subheader("Dhahran Intersection Field Data")
    st.dataframe(df[df["intersection"] == intersection_id], use_container_width=True)
