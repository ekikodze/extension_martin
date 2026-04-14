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

#so we are adding a sensitive plasmid and our new genotypes will be:

#(s, 0, 0) - no plasmid, no chromosomal resistance
#(s, 1, 0) - resistant plasmid, no chromosomal resistance
#(s,2,0) - sensitive plasmid, no chromosomal resistance

#(s,0,1) - no plasmid, chromosomal resistance
#(s,1,1) - resistant plasmid, chromosomal resistance
#(s,2,1) - sensitive plasmid, chromosomal resistance


class Simulation:
    """
    Stochastic simulation with:
    - Replication-coupled: Plasmid loss, Chromosome loss, Transposition (both ways).
    - Rate-based: Plasmid conjugation, Chromosomal HGT.git
    """
    def __init__(self, config: SimConfig):
        self.config = config
        self.population = self._init_population()
        self.time = 0.0
        self.history = []

    def _init_population(self): #setting up the starting state
        cfg = self.config
        population = defaultdict(int)
        for strain in range(1, cfg.n_strains + 1):
            population[(strain, 1, 0)] = int(cfg.K * (1-cfg.death_rate/cfg.birth_rate) / cfg.n_strains)
            #this is the equilibrium where change is 0
            #basically they already start at the carrying capacity
            #population[(strain_ID, plasmid=0, chromosome=0)] #assigning the initial number of bacteria that belong to the strain
        #the code converts a specific number of naive bacteria into resistant ones to keep the starting population size consistent
        #with the carrying capacity.

        actual_inoculum = min(population[(1, 2, 0)], cfg.inoculum) #number of sensitive cells we start with are larger than total pop of strain 1
        #so no negative population.

        #doesn't need an if statement,
        population[(1,2,0)] -= actual_inoculum #substracting from the naive pool
        population[(1,1,0)] += actual_inoculum
        return population
        # if cfg.p_and_c: #if both chromosome and plasmid
        #     if cfg.n_strains >= 2: #if more than 2 strains, strain 1 gets the plasmid, strain 2 gets the chromosomal resistance.
        #         #this is zero-sum change. it's important total population N doesn't exceed the carrying capacity K.
        #         # so the population would crash immediately.
        #         #cells are "swapped" instead of adding new ones.
        #         population[(1, 0, 0)] -= actual_inoculum
        #         population[(1, 1, 0)] += actual_inoculum
        #         population[(2, 0, 0)] -= actual_inoculum
        #         population[(2, 0, 1)] += actual_inoculum
        #     else: #if there is a single strain, inoculum is split - half of the cells get the plasmid, others get chromosomal resistance.
        #         actual_inoculum = min(population[(1, 0, 0)]//2, cfg.inoculum)
        #         population[(1, 0, 0)] -= 2 * actual_inoculum
        #         population[(1, 1, 0)] += actual_inoculum
        #         population[(1, 0, 1)] += actual_inoculum
        # elif cfg.just_p: #only the plasmid is introduced - some strain 1 cells are moved from 1,0,0 - zero-sum change
        #     population[(1, 0, 0)] -= actual_inoculum #substracting from the naive pool
        #     population[(1, 1, 0)] += actual_inoculum #adding the same amount to the plasmid pool
        # elif cfg.just_c: #if just chromosome
        #     population[(1, 0, 0)] -= actual_inoculum
        #     population[(1, 0, 1)] += actual_inoculum


    def _compute_fitness(self, strain_freq, res_freq, plasmid, chrom, strain, current_eq_res: float):
        cfg = self.config
        has_resistance = int(plasmid == 1 or chrom == 1)
        #martin's version didn't use an explicit boolean, he just summed two values and clamped the result
        #it's less readable. but fine when plasmid is binary.
        has_plasmid = int(plasmid == 1 or plasmid == 2)
        if current_eq_res < 0:
            res_comp = (1+cfg.res_benef * has_resistance)
        else:
            res_comp = (1+cfg.nfds_res_strength*(current_eq_res - res_freq) * has_resistance)
        return (1.0 - cfg.nfds * (strain_freq[strain] - cfg.eq_freq)) * (
                        res_comp - cfg.cplasmid * has_plasmid - cfg.cchrom * chrom)
        #31.03.26 - stopped here at 14:03

        # if current_eq_res < 0: #fixed benefit scenario if current target frequency
        #     res_comp = (1 + cfg.res_benef * min(1, chrom + plasmid))
        #     #this part ensure that having BOTH types of resistance doesn't double your survival benefit
        # else: #otherwise, resistance is beneficial only if it is rare compare to the target frequency.
        #     # if resistance becomes too common (res_freq > current_eq_res --> it becomes a disadvantage).
        #     res_comp = (1 + cfg.nfds_res_strength * (current_eq_res - res_freq) * min(1, chrom + plasmid))
        # return (1.0 - cfg.nfds * (strain_freq[strain] - cfg.eq_freq)) * (res_comp - cfg.cplasmid * plasmid - cfg.cchrom * chrom)
        #return statement is the NFDS - forcing the simulation maintaining multiple strains. if strain 1 becomes more common than the
        #equilibrium frequency (eq_freq), its fitness is penalized. if it's rare, its fitness gets a boost. this prevents one lucky
        #strain from wiping out the others.

        #the model is trying to find a balance where strains stay diverse (strains NFDS),
        # resistance reaches a specific useful level (Resistance NFDS)
        # redundancy - having both plasmid and chromosome is discouraged by double metabolic costs.

    def step(self):
        cfg = self.config
        new_pop = defaultdict(int)
        total_pop = sum(self.population.values())
        if total_pop == 0: return

        # Pre-calculate global donor pools for HGT
        #every cell in the whole system that has a plasmid
        plasmid_donors_res = sum(count for (s, p, c), count in self.population.items() if p == 1)
        plasmid_donors_sen = sum(count for (s, p, c), count in self.population.items() if p == 2)
        chrom_donors = sum(count for (s, p, c), count in self.population.items() if c == 1)

        # Environmental selection
        #uses the modulo operator to toggle between two target resistance levels - eq_res_1 and eq_res_2.
        #creates two different worlds with a switch between the two based on the clock.
        #if current_eq_res is hih, the environment demandes resistance - massive fitness boost.
        #if current_eq_res is low, environment rejects resistance - there is a penalty.
        #antibiotic on-off cycles. two periods - even and odd. in tth

        if cfg.fluctuation_period > 0: #if environment is fluctuating (cycles on and off) checks if it's an even or an odd cycle
            #if it's even use equilibrium eq_res_1, if it's odd use eq_res_2
            #eq_res_1 --> resistance always beneficial
            current_eq_res = cfg.eq_res_1 if int(self.time / cfg.fluctuation_period) % 2 == 0 else cfg.eq_res_2
        else: #if no fluctuations, always use eq_res_1
            #eq_res_2 --> resistance is favored until it reaches 80%
            current_eq_res = cfg.eq_res_1

        strain_freqs = defaultdict(float)
        for (s, p, c), count in self.population.items(): strain_freqs[s] += count / total_pop
        res_freq = sum(
            count for (s, p, c), count in self.population.items()
            if p == 1 or c == 1
        ) / total_pop
        # in martin's code before, he had that if p and c are non-zero, then count them as resistant.
        # but now as i added a condition that if they are equal to 1. because for plasmids it is possible to have p==2.

        #res_freq = sum(count for (s, p, c), count in self.population.items() if p or c) / total_pop
        #fraction of the population that is resistant with either mechanism

        #loop through each genotype, skip empty populations, unpack the genotype info - strain ID, if it has plasmid or not, if it has chrom or not
        for g, original_count in self.population.items():
            if original_count <= 0: continue
            strain, plasmid, chrom = g

            # --- 1. BIRTHS & DEATHS ---
            fit = self._compute_fitness(strain_freqs, res_freq, plasmid, chrom, strain, current_eq_res) #how good this genotype is
            eff_birth_rate = cfg.birth_rate * fit * (1 - total_pop / cfg.K) #growth slows down as the population approaches carrying capacity
            total_births = np.random.poisson(max(0, eff_birth_rate * original_count * cfg.tau))
            #random draw from Poisson which makes the model stochastic
            n_deaths = np.random.poisson(cfg.death_rate * original_count * cfg.tau)
            
            # --- 2. REPLICATION-COUPLED TRANSITIONS --

            # these events happen during replication (births)
            n_births_plas_loss = 0
            n_births_chrom_loss = 0
            n_births_recomb = 0 # Copy-paste

            if total_births > 0:
                if (plasmid == 1 or plasmid ==2):
                    n_births_plas_loss = np.random.binomial(total_births, cfg.p_plasmid_loss)
                if chrom == 1:
                    n_births_chrom_loss = np.random.binomial(total_births, cfg.p_chrom_loss)

                # Symmetrical Transposition: (1,0)->(1,1) OR (0,1)->(1,1)
                if (plasmid == 1 and chrom == 0) or (plasmid == 0 and chrom == 1):
                    n_births_recomb = np.random.binomial(total_births, cfg.p_recombination)
            
            n_births_parental = max(0, total_births - n_births_plas_loss - n_births_chrom_loss - n_births_recomb)
            #inherit the parent genotype

            # --- 3. RATE-BASED HGT (Contact-dependent) ---
            #this are independent of replication
            # every group that doesn't have a plasmid (p==0)
            n_hgt_plasmid_res = 0
            if plasmid == 0 and plasmid_donors_res > 0:
                p_prob_res = cfg.hgt_plasmid_rate * plasmid_donors_res * cfg.tau #this is a mass-action model
                n_hgt_plasmid_res = np.random.binomial(original_count, min(p_prob_res, 1.0))
                #out of all individuals in this genotype how many acquire a plasmid

            n_hgt_plasmid_sen = 0
            if plasmid == 0 and plasmid_donors_sen > 0:
                p_prob_sen = cfg.hgt_plasmid_rate * plasmid_donors_sen * cfg.tau  # this is a mass-action model
                n_hgt_plasmid_sen = np.random.binomial(original_count - n_hgt_plasmid_res, min(p_prob_sen, 1.0))

            n_hgt_chrom = 0
            if chrom == 0 and chrom_donors > 0:
                c_prob = cfg.hgt_chrom_rate * chrom_donors * cfg.tau
                n_hgt_chrom = np.random.binomial(original_count, min(c_prob, 1.0))

            # --- 4. FLUX CONSTRAINTS ---

            #all events that remove individuals from this genotype
            n_outgoing = n_deaths + n_hgt_plasmid_res + n_hgt_plasmid_sen + n_hgt_chrom
            if n_outgoing > original_count: #if you rmove more individuals than exist, scale everything down proportionally
                scale = original_count / n_outgoing
                n_deaths = int(n_deaths * scale)
                n_hgt_plasmid_res = int(n_hgt_plasmid_res * scale)
                n_hgt_plasmid_sen = int(n_hgt_plasmid_sen * scale)
                n_hgt_chrom = int(n_hgt_chrom * scale)

            # --- 5. UPDATE POPULATION ---

            n_survived = max(0, original_count - (n_deaths + n_hgt_plasmid_res + n_hgt_plasmid_sen + n_hgt_chrom)) #individuals that didn't die, didn't change genotype via HGT
            new_pop[g] += n_survived + n_births_parental #add to the next genotype


            # Birth transitions
            if n_births_plas_loss > 0:  new_pop[(strain, 0, chrom)] += n_births_plas_loss #lost plasmid
            if n_births_chrom_loss > 0: new_pop[(strain, plasmid, 0)] += n_births_chrom_loss #lost chromosome resistance
            if n_births_recomb > 0:     new_pop[(strain, 1, 1)] += n_births_recomb #gained both
                
            # HGT transitions
            if n_hgt_plasmid_res > 0: new_pop[(strain, 1, chrom)] += n_hgt_plasmid_res #gained plasmid
            if n_hgt_plasmid_sen > 0: new_pop[(strain, 2, chrom)] += n_hgt_plasmid_sen
            if n_hgt_chrom > 0:   new_pop[(strain, plasmid, 1)] += n_hgt_chrom #gained chrom
              
        self.population = new_pop #new population
        self.time += cfg.tau #move to the next time step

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
                        pf_res = sum(c for (s,p,ch), c in self.population.items() if p==1) / tot
                        cf = sum(c for (s,p,ch), c in self.population.items() if ch==1) / tot
                        if (cfg.stop_plasmid_invaded and pf_res > invasion_threshold) or \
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
                "plasmid_res_freq": sum(c for (s,p, ch), c in pop.items() if p == 1)/tot,
                "plasmid_sen_freq": sum(c for (s,p,ch), c in pop.items() if p ==2)/tot,
                "chrom_freq": sum(c for (s,p,ch), c in pop.items() if ch==1)/tot,
                "double_freq": sum(c for (s,p,ch), c in pop.items() if p==1 and ch==1)/tot,
                "total": tot
            })
        return pd.DataFrame(res)