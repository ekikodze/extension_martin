# ==================================
# 1. Imports and Configuration Class
# ==================================
import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from dataclasses import dataclass, field
import math
from scipy.optimize import fsolve
from scipy.special import gammaln

from config import SimConfig
@dataclass

class Simulation:
    """
    Stochastic simulation with:

    - Replication-coupled: Plasmid loss, Chromosome loss, Transposition (both ways).
    - Rate-based: Plasmid conjugation, Chromosomal HGT.
    """
    def __init__(self, config: SimConfig):
        self.config = config
        self.population = self._init_population()
        self.time = 0.0
        self.history = []

    def _init_population(self):
        cfg = self.config
        population = defaultdict(int)
        for strain in range(1, cfg.n_strains + 1):
            population[(strain, 0, 0)] = int(cfg.K * (1-cfg.death_rate/cfg.birth_rate) / cfg.n_strains)
        
        actual_inoculum = min(population[(1, 0, 0)], cfg.inoculum)
        if cfg.p_and_c:
            if cfg.n_strains >= 2:
                population[(1, 0, 0)] -= actual_inoculum
                population[(1, 1, 0)] += actual_inoculum
                population[(2, 0, 0)] -= actual_inoculum
                population[(2, 0, 1)] += actual_inoculum
            else:
                actual_inoculum = min(population[(1, 0, 0)]//2, cfg.inoculum)
                population[(1, 0, 0)] -= 2 * actual_inoculum
                population[(1, 1, 0)] += actual_inoculum
                population[(1, 0, 1)] += actual_inoculum
        elif cfg.just_p:
            population[(1, 0, 0)] -= actual_inoculum
            population[(1, 1, 0)] += actual_inoculum
        elif cfg.just_c:
            population[(1, 0, 0)] -= actual_inoculum
            population[(1, 0, 1)] += actual_inoculum
        return population

    def _compute_fitness(self, strain_freq, res_freq, plasmid, chrom, strain, current_eq_res: float):
        cfg = self.config
        if current_eq_res < 0:
            res_comp = (1 + cfg.res_benef * min(1, chrom + plasmid))
        else:
            res_comp = (1 + cfg.nfds_res_strength * (current_eq_res - res_freq) * min(1, chrom + plasmid))
        return (1.0 - cfg.nfds * (strain_freq[strain] - cfg.eq_freq)) * (res_comp - cfg.cplasmid * plasmid - cfg.cchrom * chrom)

    def step(self):
        cfg = self.config
        new_pop = defaultdict(int)
        total_pop = sum(self.population.values())
        if total_pop == 0: return

        # Pre-calculate global donor pools for HGT
        plasmid_donors = sum(count for (s, p, c), count in self.population.items() if p == 1)
        chrom_donors = sum(count for (s, p, c), count in self.population.items() if c == 1)

        # Environmental selection
        if cfg.fluctuation_period > 0:
            current_eq_res = cfg.eq_res_1 if int(self.time / cfg.fluctuation_period) % 2 == 0 else cfg.eq_res_2
        else:
            current_eq_res = cfg.eq_res_1

        strain_freqs = defaultdict(float)
        for (s, p, c), count in self.population.items(): strain_freqs[s] += count / total_pop
        res_freq = sum(count for (s, p, c), count in self.population.items() if p or c) / total_pop

        for g, original_count in self.population.items():
            if original_count <= 0: continue
            strain, plasmid, chrom = g

            # --- 1. BIRTHS & DEATHS ---
            fit = self._compute_fitness(strain_freqs, res_freq, plasmid, chrom, strain, current_eq_res)
            eff_birth_rate = cfg.birth_rate * fit * (1 - total_pop / cfg.K)
            total_births = np.random.poisson(max(0, eff_birth_rate * original_count * cfg.tau))
            n_deaths = np.random.poisson(cfg.death_rate * original_count * cfg.tau)
            
            # --- 2. REPLICATION-COUPLED TRANSITIONS ---
            n_births_plas_loss = 0
            n_births_chrom_loss = 0
            n_births_recomb = 0 # Copy-paste

            if total_births > 0:
                if plasmid == 1:
                    n_births_plas_loss = np.random.binomial(total_births, cfg.p_plasmid_loss)
                if chrom == 1:
                    n_births_chrom_loss = np.random.binomial(total_births, cfg.p_chrom_loss)
                # Symmetrical Transposition: (1,0)->(1,1) OR (0,1)->(1,1)
                if (plasmid == 1 and chrom == 0) or (plasmid == 0 and chrom == 1):
                    n_births_recomb = np.random.binomial(total_births, cfg.p_recombination)
            
            n_births_parental = max(0, total_births - n_births_plas_loss - n_births_chrom_loss - n_births_recomb)

            # --- 3. RATE-BASED HGT (Contact-dependent) ---
            n_hgt_plasmid = 0
            if plasmid == 0 and plasmid_donors > 0:
                p_prob = cfg.hgt_plasmid_rate * plasmid_donors * cfg.tau
                n_hgt_plasmid = np.random.binomial(original_count, min(p_prob, 1.0))

            n_hgt_chrom = 0
            if chrom == 0 and chrom_donors > 0:
                c_prob = cfg.hgt_chrom_rate * chrom_donors * cfg.tau
                n_hgt_chrom = np.random.binomial(original_count, min(c_prob, 1.0))

            # --- 4. FLUX CONSTRAINTS ---
            n_outgoing = n_deaths + n_hgt_plasmid + n_hgt_chrom
            if n_outgoing > original_count:
                scale = original_count / n_outgoing
                n_deaths = int(n_deaths * scale)
                n_hgt_plasmid = int(n_hgt_plasmid * scale)
                n_hgt_chrom = int(n_hgt_chrom * scale)

            # --- 5. UPDATE POPULATION ---
            n_survived = max(0, original_count - (n_deaths + n_hgt_plasmid + n_hgt_chrom))
            new_pop[g] += n_survived + n_births_parental


            # Birth transitions
            if n_births_plas_loss > 0:  new_pop[(strain, 0, chrom)] += n_births_plas_loss
            if n_births_chrom_loss > 0: new_pop[(strain, plasmid, 0)] += n_births_chrom_loss
            if n_births_recomb > 0:     new_pop[(strain, 1, 1)] += n_births_recomb
                
            # HGT transitions
            if n_hgt_plasmid > 0: new_pop[(strain, 1, chrom)] += n_hgt_plasmid
            if n_hgt_chrom > 0:   new_pop[(strain, plasmid, 1)] += n_hgt_chrom
              
        self.population = new_pop
        self.time += cfg.tau

    def run(self):
        cfg = self.config
        self.history = [(self.time, dict(self.population))]
        save_interval, next_save = cfg.tau * 10, cfg.tau * 10
        invasion_threshold = 0.99
        stop_at_time, stop_condition_met = cfg.T_max, False

        while self.time < stop_at_time:
            self.step()
            if self.time >= next_save:
                self.history.append((self.time, dict(self.population)))
                next_save += save_interval
                if not stop_condition_met:
                    tot = sum(self.population.values())
                    if tot == 0: stop_condition_met = True
                    else:
                        pf = sum(c for (s,p,ch), c in self.population.items() if p==1) / tot
                        cf = sum(c for (s,p,ch), c in self.population.items() if ch==1) / tot
                        if (cfg.stop_plasmid_invaded and pf > invasion_threshold) or \
                           (cfg.stop_chromosome_invaded and cf > invasion_threshold):
                            stop_at_time, stop_condition_met = self.time + (self.time * 0.05), True
        return self.get_results(raw=cfg.raw)

    def get_results(self, raw=False):
        if raw: return self.history
        res = []
        for t, pop in self.history:
            tot = sum(pop.values())
            if tot == 0: continue
            res.append({
                "time": t,
                "plasmid_freq": sum(c for (s,p,ch), c in pop.items() if p==1)/tot,
                "chrom_freq": sum(c for (s,p,ch), c in pop.items() if ch==1)/tot,
                "double_freq": sum(c for (s,p,ch), c in pop.items() if p==1 and ch==1)/tot,
                "total": tot
            })
        return pd.DataFrame(res)