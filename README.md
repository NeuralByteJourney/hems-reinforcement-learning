# Home Energy Management System with Reinforcement Learning

## Project Summary

This project presents a reinforcement learning–based Home Energy Management System (HEMS) for a solar-powered home with battery storage and electric vehicle integration. A Soft Actor-Critic (SAC) agent is used to optimize household energy scheduling under Ontario Time-of-Use (TOU) pricing, while SHAP-based explainability is used to improve transparency and interpretability.

## Problem

Traditional home energy management approaches often rely on fixed rules or optimization methods that struggle with uncertainty in solar generation, electricity pricing, and household demand. This project explores whether reinforcement learning can learn a more adaptive control policy for a residential energy system with photovoltaic (PV) generation, battery storage, and EV charging, while maintaining safe operation and reducing electricity cost.

## Key Results

- Achieved **15.12% electricity cost reduction** compared with an MPC baseline
- Modeled home energy scheduling as a **continuous control** problem using **Soft Actor-Critic (SAC)**
- Applied **SHAP explainability** to identify how PV output, electricity price, and load demand influence agent decisions
- Demonstrated the value of reinforcement learning for practical residential energy optimization

## Tools and Technologies

- Python
- Pandas
- NumPy
- Soft Actor-Critic (SAC)
- SHAP
- Matplotlib
- Reinforcement Learning
- Energy Optimization

## Data Availability

The original full project dataset is not fully included in this repository. The project uses time-series inputs such as:

- household load demand
- PV generation
- Ontario TOU pricing
- EV charging availability assumptions


