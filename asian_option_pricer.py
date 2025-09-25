```python
import numpy as np
from matplotlib import pyplot as plt

# ===================================================================
# PROJECT: Monte Carlo Pricer for Asian Options
# DESCRIPTION: This script prices Asian options and calculates their
#              Greeks (Delta, Gamma, Vega) using Monte Carlo simulation.
# ===================================================================


def get_sampling_days(step_size: int, total_steps: int) -> list:
    """
    Generates a list of days on which the asset price is sampled for the average.
    
    Args:
        step_size: The interval between sampling days (e.g., 15 days).
        total_steps: The total number of steps in the simulation (e.g., 252 for a year).
    
    Returns:
        A list of indices for the sampling days.
    """
    return list(range(step_size, total_steps + 1, step_size))


def price_asian_option_single(S_0: float, K: float, sigma: float, T: float, M: int, N: int, r: float) -> float:
    """
    Prices a standard Asian call option on a single asset using Monte Carlo simulation.

    Args:
        S_0: Initial price of the underlying asset.
        K: Strike price of the option.
        sigma: Volatility of the underlying asset.
        T: Time to maturity (in years).
        M: Number of time steps in the simulation (e.g., 252 for daily steps in a year).
        N: Number of Monte Carlo simulation paths.
        r: Annual risk-free interest rate.

    Returns:
        The estimated price of the Asian call option.
    """
    dt = T / M
    sampling_days = get_sampling_days(15, M)

    # Initialize asset price matrix
    S = np.zeros((M + 1, N))
    S[0] = S_0

    # Simulate price paths using Geometric Brownian Motion
    for t in range(1, M + 1):
        z = np.random.standard_normal(N)
        S[t] = S[t-1] * np.exp((r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z)

    # Calculate the average price over the sampling days for each path
    average_price = np.mean(S[sampling_days, :], axis=0)

    # Calculate the option payoff for each path
    payoff = np.maximum(average_price - K, 0)

    # Discount the average payoff to present value
    option_price = np.exp(-r * T) * np.mean(payoff)
    
    return option_price


def price_asian_option_correlated(S_0: float, S_1: float, K: float, s0: float, s1: float, T: float, M: int, N: int, r: float, rho: float) -> float:
    """
    Prices an Asian call option on a weighted basket of two correlated assets.

    Args:
        S_0, S_1: Initial prices of the two assets (e.g., Coke and Iron Ore).
        K: Strike price of the option on the basket.
        s0, s1: Volatilities of the respective assets.
        T, M, N, r: Standard simulation parameters (see above).
        rho: Correlation coefficient between the two assets.
    
    Returns:
        The estimated price of the basket Asian call option.
    """
    dt = T / M
    sampling_days = get_sampling_days(15, M)
    
    S0_paths = np.zeros((M + 1, N))
    S1_paths = np.zeros((M + 1, N))
    basket_paths = np.zeros((M + 1, N))

    S0_paths[0], S1_paths[0] = S_0, S_1
    basket_paths[0] = 0.5 * S_0 + 1.5 * S_1

    for t in range(1, M + 1):
        # Generate correlated random variables
        z1 = np.random.standard_normal(N)
        z2 = rho * z1 + np.sqrt(1 - rho**2) * np.random.standard_normal(N)
        
        # Simulate paths for each asset
        S0_paths[t] = S0_paths[t-1] * np.exp((r - 0.5 * s0**2) * dt + s0 * np.sqrt(dt) * z1)
        S1_paths[t] = S1_paths[t-1] * np.exp((r - 0.5 * s1**2) * dt + s1 * np.sqrt(dt) * z2)
        
        # Calculate the basket value at each step
        basket_paths[t] = 0.5 * S0_paths[t] + 1.5 * S1_paths[t]

    average_basket_price = np.mean(basket_paths[sampling_days, :], axis=0)
    payoff = np.maximum(average_basket_price - K, 0)
    option_price = np.exp(-r * T) * np.mean(payoff)

    return option_price


def calculate_greeks(S_0: float, K: float, sigma: float, T: float, M: int, N: int, r: float):
    """
    Calculates Delta and Gamma for an Asian option across a range of underlying prices.
    """
    underlying_prices = []
    option_prices = []
    
    # Calculate option prices for a range of initial asset prices
    for i in range(200):
        price = S_0 - 2000 + i * 20
        underlying_prices.append(price)
        option_prices.append(price_asian_option_single(price, K, sigma, T, M, N, r))

    # Calculate Delta (first derivative of price w.r.t. asset price)
    deltas = np.gradient(option_prices, 20)
    
    # Calculate Gamma (second derivative)
    gammas = np.gradient(deltas, 20)
    
    return underlying_prices, deltas, gammas


def calculate_vega(S_0: float, K: float, sigma: float, T: float, M: int, N: int, r: float):
    """
    Calculates Vega for an Asian option across a range of underlying prices.
    """
    underlying_prices = []
    vegas = []
    d_sigma = 0.01  # A small change in volatility
    sigma_plus = sigma + d_sigma

    for i in range(200):
        price = S_0 - 2000 + i * 20
        underlying_prices.append(price)
        
        # Price option with original and bumped volatility
        price_original = price_asian_option_single(price, K, sigma, T, M, N, r)
        price_bumped = price_asian_option_single(price, K, sigma_plus, T, M, N, r)
        
        # Vega is the change in price for a 1% change in volatility
        vega = (price_bumped - price_original) / d_sigma
        vegas.append(vega)
        
    return underlying_prices, vegas


def plot_greeks(underlying_prices, deltas, gammas, vegas, strike_price):
    """
    Generates and displays plots for Delta, Gamma, and Vega.
    """
    # Plot Delta
    plt.figure(figsize=(10, 8))
    plt.plot(underlying_prices, deltas, linestyle="-")
    plt.xlabel("Underlying Asset Price", fontsize=20)
    plt.ylabel('Delta', fontsize=20)
    plt.title('Asian Option Delta', fontsize=22)
    plt.grid(True)
    plt.show()

    # Plot Gamma
    plt.figure(figsize=(10, 8))
    plt.plot(underlying_prices, gammas, linestyle="-")
    plt.xlabel("Underlying Asset Price", fontsize=20)
    plt.ylabel('Gamma', fontsize=20)
    plt.title('Asian Option Gamma', fontsize=22)
    plt.axvline(x=strike_price, color='r', linestyle='--', label=f'Strike Price = {strike_price}')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Plot Vega
    plt.figure(figsize=(10, 8))
    plt.plot(underlying_prices, vegas, linestyle="-")
    plt.xlabel("Underlying Asset Price", fontsize=20)
    plt.ylabel('Vega', fontsize=20)
    plt.title('Asian Option Vega', fontsize=22)
    plt.axvline(x=strike_price, color='r', linestyle='--', label=f'Strike Price = {strike_price}')
    plt.legend()
    plt.grid(True)
    plt.show()


# --- Main Execution Block ---
if __name__ == '__main__':
    # --- Script Parameters ---
    S0 = 2881.0       # Initial underlying price
    K_strike = 2881.0  # Strike price
    SIGMA_vol = 0.06023# Volatility
    T_maturity = 1.0   # Time to maturity in years
    M_steps = 252      # Number of time steps per year
    N_sims = 100000    # Number of Monte Carlo simulations
    R_rate = 0.0232    # Annual risk-free rate

    # --- Run Calculations ---
    # 1. Price a standard Asian option
    option_price = price_asian_option_single(S0, K_strike, SIGMA_vol, T_maturity, M_steps, N_sims, R_rate)
    print(f"Calculated Asian Option Price: {option_price:.4f}")

    # 2. Calculate Greeks
    print("Calculating Greeks (Delta, Gamma, Vega)... This may take a moment.")
    prices, deltas, gammas = calculate_greeks(S0, K_strike, SIGMA_vol, T_maturity, M_steps, N_sims, R_rate)
    _, vegas = calculate_vega(S0, K_strike, SIGMA_vol, T_maturity, M_steps, N_sims, R_rate)
    
    # 3. Plot the results
    plot_greeks(prices, deltas, gammas, vegas, K_strike)
