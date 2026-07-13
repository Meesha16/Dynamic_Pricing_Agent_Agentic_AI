import numpy as py

def apply_elasticity(baseline_demand, current_price, candidate_price, elasticity = 1.2):
    if current_price <= 0:
        return baseline_demand
    adjusted_demand = (baseline_demand *(candidate_price / current_price) ** (-elasticity))
    adjusted_demand = max(0, adjusted_demand)
    return adjusted_demand
