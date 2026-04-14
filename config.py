# config.py

from dataclasses import dataclass, field

# ==================================
# Both stochastic and deterministic models will import from this file.
# ==================================

@dataclass
class SimConfig:
    # --- Core Parameters ---
    n_strains: int = 10
    K: int = 1e8
    birth_rate: float = 1.0
    death_rate: float = 0.15
    tau: float = 0.5  # Used by stochastic model, ignored by deterministic
    T_max: float = 2000000.0

        #2000000.0
    
    # --- Genetics and Fitness ---
    inoculum: int = 1e6
    cplasmid: float = 0.075 #0.1 changed
    cchrom: float = 0.02 #changed
    res_benef: float = 0.2

    ab_trigger_threshold: float = 0.99  # Time to introduce Pab when Chrom A hits this freq
    
    # --- HGT and Recombination ---
    hgt_plasmid_rate: float = 0.02 #1e-12 changed
    hgt_chrom_rate: float = 1e-19 #changed
    p_recombination: float =1e-4    #decreasing it now from 1e-7
    p_plasmid_loss: float = 0.005 #1e-4 changed
    p_chrom_loss: float = 0*1e-7 #changed
    
    # --- Ecological Dynamics ---
    nfds: float = 10.0
    eq_res_1: float = -1.0 #
    eq_res_2: float = 0.8
    nfds_res_strength: float = 1.0
    fluctuation_period: float = -1.0
    
    # --- Scenario Flags ---
    #just_p: bool = False
    #just_c: bool = False
    #p_and_c: bool = False
    #c_in_p: bool = False
    #pc_in_p: bool = False
    
    # --- Output/Control Flags ---
    # Stop if plasmid (P-only) frequency exceeds a threshold
    stop_plasmid_invaded: bool = False
    # Stop if chromosome (C-only) frequency exceeds a threshold
    stop_chromosome_invaded: bool = False
    
    raw: bool = False
    
    # --- Calculated Parameters (do not set directly) ---
    eq_freq: float = field(init=False)

    def __post_init__(self):
        """Calculate dependent parameters after initialization."""
        self.eq_freq = 1 / self.n_strains