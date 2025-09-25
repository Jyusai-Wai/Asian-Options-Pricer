# Monte Carlo Pricer for Asian Options in Python

This project provides a Python-based toolkit for pricing Asian options using the Monte Carlo simulation method. It includes functions to price standard Asian options as well as those on a basket of correlated assets. Additionally, the script calculates and visualizes key option sensitivities, known as the "Greeks": Delta, Gamma, and Vega.

## Features

-   **Standard Asian Option Pricing**: Implements a Monte Carlo simulation to price an Asian option on a single underlying asset.
-   **Correlated Basket Asian Option Pricing**: Extends the model to price an Asian option on a basket of two correlated assets (e.g., coke and iron ore), using a Cholesky decomposition-like method to generate correlated random walks.
-   **Calculation of Greeks**:
    -   **Delta**: Measures the rate of change of the option price with respect to changes in the underlying asset's price.
    -   **Gamma**: Measures the rate of change in Delta with respect to changes in the underlying asset's price.
    -   **Vega**: Measures sensitivity to volatility, i.e., the rate of change of the option price with respect to the volatility of the underlying asset.
-   **Visualization**: Generates plots for Delta, Gamma, and Vega as a function of the underlying asset's price, providing an intuitive understanding of the option's risk profile.
-   **Geometric Brownian Motion (GBM)**: The simulation assumes that the underlying asset prices follow a Geometric Brownian Motion.

## Required Libraries

Ensure you have the following Python libraries installed. You can install them using pip:
```bash
pip install numpy matplotlib
