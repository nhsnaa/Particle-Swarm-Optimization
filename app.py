import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from pso_baseline import (
    REFERENCE_OPTIMA,
    evaluate_intersection,
    get_intersection_data,
    load_traffic_data,
    run_all_and_save,
    run_mopso,
    run_pso,
)

st.set_page_config(page_title="Traffic Signal PSO & MOPSO", page_icon="🚦", layout="wide")
st.title("🚦 Traffic Signal Optimization — Particle Swarm Optimization (PSO)")
st.markdown(
    "Dhahran Dataset | **J1: 2 lanes (3,600 veh/h)**, **J2: 3 lanes (5,400 veh/h)** | "
    "**Green: 8–45s**, **Cycle: 60–180s**, **Lost time: 20s**."
)

df = load_traffic_data("dhahran_traffic_signal_data.csv")

required_files = [
    f"results/{prefix}_j{j}_{kind}.csv"
    for j in [1, 2]
    for prefix, kinds in [
        ("pso", ["30runs", "convergence"]),
        ("mopso", ["30runs", "pareto_all30", "convergence"]),
    ]
    for kind in kinds
]
if not all(os.path.exists(f) for f in required_files):
    with st.spinner("Generating all 30-run saved CSV results (~60s one-time setup, please don't refresh)..."):
        run_all_and_save("results")

st.sidebar.header("1. Junction & Constraints")
inter_id = st.sidebar.selectbox("Select Junction", options=[1, 2], index=0)
min_g = st.sidebar.slider("Min Green (s)", 5, 20, 8)
max_g = st.sidebar.slider("Max Green (s)", 30, 90, 45)
min_c, max_c = st.sidebar.slider("Cycle Bounds (s)", 40, 240, (60, 180))

st.sidebar.header("2. PSO Hyperparameters")
w = st.sidebar.slider("Inertia Weight (w)", 0.1, 1.0, 0.70, 0.05)
c1 = st.sidebar.slider("Cognitive (c1)", 0.5, 2.5, 1.50, 0.1)
c2 = st.sidebar.slider("Social (c2)", 0.5, 2.5, 1.50, 0.1)

q, s, curr_g, curr_L = get_intersection_data(df, inter_id)
_, _, base_avg, base_worst = evaluate_intersection(curr_g, q, s, L=curr_L, min_c=40.0, max_c=300.0)
base_cycle = np.sum(curr_g) + curr_L

so_df = pd.read_csv(f"results/pso_j{inter_id}_30runs.csv")
conv_df = pd.read_csv(f"results/pso_j{inter_id}_convergence.csv")
mo_df = pd.read_csv(f"results/mopso_j{inter_id}_30runs.csv")
pareto_all_df = pd.read_csv(f"results/mopso_j{inter_id}_pareto_all30.csv")
mo_conv_df = pd.read_csv(f"results/mopso_j{inter_id}_convergence.csv")

best_row = so_df.loc[so_df["avg_delay_s"].idxmin()]
saved_best_g = np.array([best_row["g_NB"], best_row["g_SB"], best_row["g_WB"], best_row["g_EB"]])
best_hv_run = int(mo_df.loc[mo_df["hypervolume"].idxmax(), "run"])
pareto_best_df = pareto_all_df[pareto_all_df["run"] == best_hv_run]

def build_sim_fig(t_sec, green_times, q_rates, s_rates, title_text):
    phase_starts, curr_t = [], 0.0
    for g_dur in green_times:
        phase_starts.append((curr_t, curr_t + g_dur, curr_t + g_dur + 3.0, curr_t + g_dur + 5.0))
        curr_t += g_dur + 5.0
    total_c = curr_t
    t_mod = t_sec % total_c

    colors, states, queues = [], [], []
    for i in range(4):
        g_s, g_e, y_e, _ = phase_starts[i]
        if g_s <= t_mod < g_e:
            colors.append("#22c55e"); states.append("GREEN")
            q_now = max(0.0, q_rates[i] * (total_c - green_times[i]) - max(s_rates[i] - q_rates[i], 0.1) * (t_mod - g_s))
        elif g_e <= t_mod < y_e:
            colors.append("#eab308"); states.append("YELLOW")
            q_now = q_rates[i] * (t_mod - g_e)
        else:
            colors.append("#ef4444"); states.append("RED")
            t_red = (t_mod - g_e) if t_mod >= g_e else (total_c - g_e + t_mod)
            q_now = q_rates[i] * t_red
        queues.append(round(q_now, 1))

    fig = go.Figure()
    fig.add_shape(type="rect", x0=-1.5, y0=-6, x1=1.5, y1=6, fillcolor="#334155", line_width=0)
    fig.add_shape(type="rect", x0=-6, y0=-1.5, x1=6, y1=1.5, fillcolor="#334155", line_width=0)
    light_coords = [(-0.75, -1.9), (0.75, 1.9), (1.9, -0.75), (-1.9, 0.75)]
    label_coords = [(-0.75, -4.5), (0.75, 4.5), (4.5, -0.75), (-4.5, 0.75)]
    names = ["NB", "SB", "WB", "EB"]

    for i in range(4):
        lx, ly = light_coords[i]; tx, ty = label_coords[i]
        fig.add_trace(go.Scatter(
            x=[lx], y=[ly], mode="markers+text",
            marker=dict(size=26, color=colors[i], line=dict(color="white", width=2)),
            text=[names[i]], textposition="middle center",
            textfont=dict(color="white", size=10, family="Arial Black"), showlegend=False,
        ))
        fig.add_annotation(
            x=tx, y=ty, text=f"<b>{names[i]} ({states[i]})</b><br>Queue: {queues[i]:.0f}<br>Green: {green_times[i]:.1f}s",
            showarrow=False, font=dict(color="white", size=11), bgcolor="rgba(15,23,42,0.8)",
            bordercolor=colors[i], borderwidth=2, borderpad=4,
        )
    fig.update_layout(
        title=f"{title_text} — {t_mod:.0f}s / {total_c:.0f}s",
        xaxis=dict(range=[-6, 6], visible=False), yaxis=dict(range=[-6, 6], visible=False, scaleanchor="x"),
        height=400, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="#1e293b",
    )
    return fig

tab_saved, tab_live, tab_sim = st.tabs([
    "📊 Saved 30-Run Results (Default)",
    "⚡ Live Run Interactive Optimizer",
    "🚦 Intersection Simulation",
])

with tab_saved:
    st.subheader(f"Saved Single-Objective PSO Summary — Junction {inter_id} (30 Runs, 40×100)")
    c1_m, c2_m, c3_m, c4_m, c5_m = st.columns(5)
    c1_m.metric("Existing Baseline Delay", f"{base_avg:.2f} s/veh", f"Worst: {base_worst:.2f}s", delta_color="off")
    c2_m.metric("Best / Mean Delay", f"{so_df['avg_delay_s'].min():.2f} / {so_df['avg_delay_s'].mean():.2f}s", f"-{so_df['reduction_pct'].mean():.1f}%")
    c3_m.metric("Worst / Std Dev", f"{so_df['avg_delay_s'].max():.2f}s / ±{so_df['avg_delay_s'].std():.4f}")
    c4_m.metric(f"Acc Gap (vs {REFERENCE_OPTIMA[inter_id]})", f"{so_df['accuracy_gap_pct'].mean():.4f}%", f"Conv Gen (1.01): {so_df['convergence_gen'].mean():.1f}", delta_color="off")
    c5_m.metric("Mean Runtime", f"{so_df['runtime_s'].mean():.4f} s")

    col_a, col_b = st.columns(2)
    with col_a:
        mean_curve = conv_df.mean(axis=0).values
        fig_c = px.line(x=np.arange(1, 101), y=mean_curve, labels={"x": "Iteration", "y": "Mean Best Delay (s/veh)"}, title="Single-Obj Mean Convergence Curve (30 Runs)")
        st.plotly_chart(fig_c, width="stretch", key="saved_conv")
    with col_b:
        fig_p = px.scatter(
            pareto_best_df, x="avg_delay_s", y="worst_approach_delay_s",
            hover_data=["g_NB", "g_SB", "g_WB", "g_EB", "cycle_s"],
            title=f"Best Run Pareto Front (Run #{best_hv_run}, Normalized HV = {mo_df['hypervolume'].max():.4f})",
        )
        fig_p.update_traces(marker=dict(size=10, color="#10b981"))
        st.plotly_chart(fig_p, width="stretch", key="saved_pareto")

    st.subheader("Multi-Objective 30-Run Summary (40×300 = 12,000 Evals, Normalized HV vs (1, 1))")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Best Avg Delay (Mean±Std)", f"{mo_df['min_avg_delay_s'].mean():.2f} ± {mo_df['min_avg_delay_s'].std():.2f}s")
    m2.metric("Best Worst-Lane (Mean±Std)", f"{mo_df['min_worst_delay_s'].mean():.2f} ± {mo_df['min_worst_delay_s'].std():.2f}s")
    m3.metric("Normalized HV (Mean±Std)", f"{mo_df['hypervolume'].mean():.4f} ± {mo_df['hypervolume'].std():.4f}")
    m4.metric("Mean Runtime / Run", f"{mo_df['runtime_s'].mean():.3f} s")

    st.plotly_chart(
        px.line(x=np.arange(1, 301), y=mo_conv_df.mean(axis=0).values, labels={"x": "Iteration", "y": "Mean Normalized Hypervolume"}, title="Multi-Objective Hypervolume Convergence (30 Runs)"),
        width="stretch",
        key="saved_mo_conv",
    )

    with st.expander("View All Saved CSV Tables (30 Runs, Pareto Plans & Convergence)"):
        st.write("**Single-Objective 30 Runs**")
        st.dataframe(so_df, width="stretch")
        st.write("**Multi-Objective 30 Runs Summary**")
        st.dataframe(mo_df, width="stretch")
        st.write("**All 30 Runs Pareto Plans (`mopso_pareto_all30.csv`)**")
        st.dataframe(pareto_all_df, width="stretch")

with tab_live:
    st.subheader("Run Live PSO & MOPSO with Custom Sidebar Parameters")
    if st.button("🚀 Run Live Single-Objective (40×100) & Multi-Objective (40×300)"):
        bg, bd, hist, c_gen, rt = run_pso(q, s, 40, 100, float(min_g), float(max_g), float(min_c), float(max_c), w, c1, c2, seed=42)
        p_pos, p_objs, hv, hv_hist, mo_rt = run_mopso(q, s, base_avg, base_worst, 40, 300, float(min_g), float(max_g), float(min_c), float(max_c), w, c1, c2, max_archive=40, seed=42)

        l1, l2, l3, l4 = st.columns(4)
        l1.metric("Live Single-Obj Delay", f"{bd:.2f} s/veh", f"Conv Gen: {c_gen}")
        l2.metric("Live Green [NB, SB, WB, EB]", str(np.round(bg, 1).tolist()))
        l3.metric("Live Pareto Plans", f"{len(p_pos)} plans", f"Norm HV: {hv:.4f}")
        l4.metric("Live Runtime (SO / MO)", f"{rt:.3f}s / {mo_rt:.2f}s")

        live_pareto = pd.DataFrame({
            "Average Delay (s/veh)": np.round(p_objs[:, 0], 2),
            "Worst Approach Delay (s/veh)": np.round(p_objs[:, 1], 2),
            "Green [NB, SB, WB, EB]": [str(np.round(g, 1).tolist()) for g in p_pos],
        })
        st.plotly_chart(px.scatter(live_pareto, x="Average Delay (s/veh)", y="Worst Approach Delay (s/veh)", title="Live MOPSO Pareto Front"), width="stretch", key="live_pareto_plot")

with tab_sim:
    sim_t = st.slider("Cycle Time (s)", 0, int(max(base_cycle, best_row["cycle_s"])), 15)
    sc1, sc2 = st.columns(2)
    sc1.plotly_chart(build_sim_fig(sim_t, curr_g, q, s, f"Existing ({base_avg:.2f}s delay)"), width="stretch", key="sim_base")
    sc2.plotly_chart(build_sim_fig(sim_t, saved_best_g, q, s, f"PSO Optimized ({best_row['avg_delay_s']:.2f}s delay)"), width="stretch", key="sim_opt")
