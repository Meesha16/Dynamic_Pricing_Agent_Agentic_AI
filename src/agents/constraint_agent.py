import pandas as pd

def check_constraints(product, candidate_price, predicted_demand):
    valid = True
    reasons = []
    current_price = product["unit_price"]
    customers = product["customers"]
    avg_comp = product["avg_comp_price"]

    if predicted_demand > customers:
        valid = False
        reasons.append("Predicted demand exceeds customers.")

    if candidate_price < current_price * 0.80:
        valid = False
        reasons.append("Price below allowed range.")

    if candidate_price > current_price * 1.20:
        valid = False
        reasons.append("Price above allowed range.")

    if candidate_price > avg_comp * 1.5:
        valid = False
        reasons.append("Price much higher than competitors.")

    if candidate_price < avg_comp * 0.5:
        valid = False
        reasons.append("Price unrealistically cheaper than competitors.")

    return valid, reasons