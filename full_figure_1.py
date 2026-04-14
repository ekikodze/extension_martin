#!/usr/bin/env python3
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import multiprocessing as mp
import os

from config import SimConfig
from simulation_stochastic import Simulation

Fontsize=18

# --- Configuration ---
DATA_DIR = "/Users/ekikodze/Library/CloudStorage/OneDrive-UniversitédeLausanne/PhD_plasmids/4-martin_extension/python/data"
FIGURES_DIR = "/Users/ekikodze/Library/CloudStorage/OneDrive-UniversitédeLausanne/PhD_plasmids/4-martin_extension/python/plots"
DB_FILE = os.path.join(DATA_DIR, "combined_dynamics_db.csv")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

# ==========================================================
# DATA PROCESSING HELPERS
# ==========================================================

def process_raw_to_frequencies(raw_results):
    """Converts Muller-style raw data into frequency DataFrame."""
    rows = []
    for t, pop_dict in raw_results:
        total_pop = sum(pop_dict.values())
        if total_pop == 0: continue

        # Calculate raw counts for each resistance state
        p_res = sum(v for (s, p, c), v in pop_dict.items() if p == 1)
        p_sen = sum(v for (s, p, c), v in pop_dict.items() if p == 2)
        chrom = sum(v for (s, p, c), v in pop_dict.items() if c == 1)
        both = sum(v for (s, p, c), v in pop_dict.items() if (p == 1 or p == 2) and c == 1)

        rows.append({
            'time': t,
            'plasmid_res_freq': p_res / total_pop,
            'plasmid_sen_freq': p_sen / total_pop,
            'chrom_freq': chrom / total_pop,
            'double_freq': both / total_pop
        })
    return pd.DataFrame(rows)

def pad_and_forward_fill(df, num_points=500):
    """Pads replicates to common time axis for clean averaging."""
    if df.empty: return df
    t_max = df['time'].max()
    new_time = np.linspace(0, t_max, num=num_points)
    def resample_group(group):
        group = group.sort_values('time')
        target = pd.DataFrame({'time': new_time})
        return pd.merge_asof(target, group, on='time', direction='backward')
    return df.groupby(['n_strains', 'replicate'], group_keys=False).apply(resample_group).reset_index(drop=True)

# ==========================================================
# WORKERS & SIMULATION RETRIEVAL
# ==========================================================

def run_sim_worker(nstrain, replicate_id):
    """Parallel worker: returns frequency data only to keep memory low."""
    config = SimConfig(n_strains=nstrain, stop_chromosome_invaded=True,  raw=True)
    sim = Simulation(config)
    raw_data = sim.run()
    freq_df = process_raw_to_frequencies(raw_data)
    freq_df['n_strains'] = nstrain
    freq_df['replicate'] = replicate_id
    return freq_df

def get_representative_muller_data(nstrain):
    """Runs a single simulation and returns RAW data for Muller plot."""
    config = SimConfig(n_strains=nstrain, stop_chromosome_invaded=True, raw=True)
    sim = Simulation(config)
    return sim.run()

def get_averaged_data(nsims, n_range, num_processes):
    """Handles DB check and parallel simulation of frequencies."""
    existing_df = pd.DataFrame()
    if os.path.exists(DB_FILE):
        existing_df = pd.read_csv(DB_FILE)

    tasks = []
    for n in n_range:
        completed = []
        if not existing_df.empty:
            completed = existing_df[existing_df['n_strains'] == n]['replicate'].unique()
        for i in range(nsims):
            if i not in completed:
                tasks.append((n, i))

    if tasks:
        print(f"Running {len(tasks)} missing simulations in parallel...")
        with mp.Pool(processes=num_processes) as pool:
            new_results = pool.starmap(run_sim_worker, tasks)
        df_new = pd.concat(new_results, ignore_index=True)
        df_new.to_csv(DB_FILE, mode='a', index=False, header=not os.path.exists(DB_FILE))
        existing_df = pd.read_csv(DB_FILE)

    return pad_and_forward_fill(existing_df)

# ==========================================================
# PLOTTING FUNCTIONS
# ==========================================================

def make_muller_subplot(raw_data, ax):
    """Renders Muller plot on a specific axis with internal stacking logic."""
    status_map = {(0,0): "none", (1,0): "plasmid_res", (2,0): "plasmid_sen",
                  (0,1): "chromosome", (2,1): "chromosome_sen", (1,1): "both"}
    status_order = ["both", "chromosome", "chromosome_sen", "plasmid_sen", "plasmid_res", "none"]
    status_colors = {"none": "#d9d9d9",
                     "chromosome": "#7786C7",
                     "chromosome_sen": "#BE77C7",
                     "plasmid_sen": "#FFD700",
                     "plasmid_res": "#e37777",
                     "both": "#77c77a"}

    rows = []

    for t, pop_dict in raw_data:
        for (strain, plasmid, chrom), count in pop_dict.items():
            rows.append({"time": t, "strain": strain, "status": status_map[(plasmid, chrom)], "population": count})
    df = pd.DataFrame(rows)
    df["lineage"] = list(zip(df["strain"], df["status"]))
    pivot_df = df.pivot(index="time", columns="lineage", values="population").fillna(0)

    if len(pivot_df) > 1500:
        pivot_df = pivot_df.iloc[::len(pivot_df)//1500]

    sorted_cols = sorted(pivot_df.columns, key=lambda x: (x[0], status_order.index(x[1])))
    pivot_df = pivot_df[sorted_cols]
    plot_colors = [status_colors[status] for (strain_id, status) in pivot_df.columns]

    ax.stackplot(pivot_df.index, pivot_df.T, colors=plot_colors, edgecolor='white', linewidth=0.5, rasterized=True)
    ax.set_xlim(0, df["time"].max())
    ax.set_ylabel("Total Population", fontsize=Fontsize)
    ax.set_xlabel("Time", fontsize=Fontsize)

def make_dynamics_subplot(df, ax, n):
    """Renders Line dynamics with SD shading."""
    data = df[df['n_strains'] == n]
    # Colors matching Muller categories
    sns.lineplot(x='time', y='plasmid_res_freq', data=data, ax=ax, label='Plasmid Res', color="#e37777", errorbar='sd', lw=2)
    sns.lineplot(x='time', y='plasmid_sen_freq', data=data, ax=ax, label='Plasmid Sen', color="#e3CA77", errorbar='sd', lw=2)
    sns.lineplot(x='time', y='chrom_freq', data=data, ax=ax, label='Chromosome', color="#7aa6d9", errorbar='sd', lw=2)
    sns.lineplot(x='time', y='double_freq', data=data, ax=ax, label='Double', color="#77c77a", errorbar='sd', lw=2)
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(f"n = {n}", fontsize=25)
    ax.set_ylabel("Frequency", fontsize=Fontsize)
    ax.set_xlabel("Time", fontsize=Fontsize)
    ax.legend(loc='lower right', fontsize='small')

# ==========================================================
# MAIN ASSEMBLY
# ==========================================================

def run_full_figure(nsims=20):
    n_vals = [1, 20]
    num_processes = 10

    # 1. Prepare Data
    print("Gathering dynamics data...")
    avg_df = get_averaged_data(nsims, n_vals, num_processes)

    print("Running Muller representative simulations...")
    muller_n1 = get_representative_muller_data(1)
    muller_n20 = get_representative_muller_data(20)

    # 2. Setup Figure
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # a) Top Left: Dynamics n=1
    make_dynamics_subplot(avg_df, axes[0, 0], 1)
    # b) Top Right: Dynamics n=20
    make_dynamics_subplot(avg_df, axes[0, 1], 20)
    # c) Bottom Left: Muller n=1
    make_muller_subplot(muller_n1, axes[1, 0])
    # d) Bottom Right: Muller n=20
    make_muller_subplot(muller_n20, axes[1, 1])

    # 3. Label Subfigures (a, b, c, d)
    labels = [('a', 0, 0), ('b', 0, 1), ('c', 1, 0), ('d', 1, 1)]
    for label, r, c in labels:
        axes[r, c].text(-0.1, 1.1, label, transform=axes[r, c].transAxes,
                        fontsize=30, va='top', ha='right')

    plt.tight_layout(pad=3.0)
    save_path = os.path.join(FIGURES_DIR, "combined_dynamics_muller1.pdf")
    plt.savefig(save_path, dpi=300)
    print(f"Final figure saved to: {save_path}")
    plt.show()

if __name__ == "__main__":
    run_full_figure(nsims=10)
