import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.arima.model import ARIMA
from arch import arch_model
import plotly.graph_objects as go

st.set_page_config(page_title="Portfolio Risk Tool", layout="wide")
st.title("📈 Portfolio Risk Tool")

# Sidebar inputs 
with st.sidebar:
    st.header("Portfolio Settings")
    default_tickers = [
        "MSFT", "AAPL", "GOOGL", "AMZN", "TSLA", "META", "NVDA", "JPM", "V", "UNH",
        "TLT", "BND", "GLD", "SLV", "SPY", "QQQ", "BTC-USD", "ETH-USD",
        "^GSPC",  # S&P 500 Index
        "^DJI",   # Dow Jones Industrial Average
        "^IXIC",  # NASDAQ Composite
        "^FTSE",  # FTSE 100
        "^N225"   # Nikkei 225
    ]
    tickers = st.multiselect(
        "Select assets for your portfolio:",
        default_tickers,
        default=default_tickers[:3]
    )

    initial_investment = st.number_input(
        "Initial Investment ($):", min_value=100, value=1000, step=100
    )

    risk_pref = st.selectbox("Risk preference:", ["Conservative", "Balanced", "Aggressive"])
    risk_map = {"Conservative": 0.01, "Balanced": 0.02, "Aggressive": 0.04}
    risk_free_rate = risk_map[risk_pref]

    years = st.slider("Investment Horizon (years):", 1, 30, 10)
    simulations = st.slider("Number of Simulations:", 100, 5000, 1000, step=100)

    crisis_periods = {
        "Global Financial Crisis (2008)": ("2007-10-01", "2009-03-31"),
        "COVID-19 Crash (2020)": ("2020-02-01", "2020-05-01"),
        "Dot-com Bubble Burst (2000)": ("2000-03-01", "2002-10-01"),
    }
    crisis = st.selectbox("Stress Test:", ["None"] + list(crisis_periods.keys()))

if len(tickers) < 2:
    st.warning("Please select at least two assets for portfolio optimization.")
    st.stop()

# Fetch data 
@st.cache_data
def load_data(tickers):
    data = yf.download(tickers, period="5y")["Close"]
    return data

data = load_data(tickers)
log_returns = np.log(data / data.shift(1)).dropna()

# ARIMA + GARCH predictions
predicted_means = []
predicted_returns = []

for ticker in tickers:
    asset_returns = log_returns[ticker].dropna()

    # ARIMA for mean
    arima_model = ARIMA(asset_returns, order=(1, 0, 1))
    arima_fit = arima_model.fit()
    arima_forecast = arima_fit.forecast(steps=252)

    # GARCH for volatility
    garch_model = arch_model(asset_returns, vol='Garch', p=1, q=1)
    garch_fit = garch_model.fit(disp='off')
    garch_forecast = garch_fit.forecast(horizon=252)
    daily_vol = np.sqrt(garch_forecast.variance.values[-1, :])

    simulated_returns = arima_forecast.values + np.random.normal(0, daily_vol)
    simulated_returns = np.clip(simulated_returns, -0.05, 0.05)
    geom_mean = np.prod(1 + simulated_returns) ** (252 / len(simulated_returns)) - 1
    predicted_means.append(geom_mean)
    predicted_returns.append(simulated_returns)

predicted_returns_matrix = np.array(predicted_returns)
predicted_cov = np.cov(predicted_returns_matrix) * 252
hist_cov = log_returns.cov() * 252
predicted_cov = 0.5 * predicted_cov + 0.5 * hist_cov
predicted_means = np.clip(predicted_means, -0.2, 0.3)

mean_returns = predicted_means
cov_matrix = predicted_cov

# Portfolio optimisation 
num_portfolios = 500
results = np.zeros((num_portfolios, 3))
weight_array = []

for _ in range(num_portfolios):
    weights = np.random.random(len(tickers))
    weights /= weights.sum()
    weights = np.clip(weights, 0, 0.5)
    weights /= weights.sum()
    weight_array.append(weights)

    port_return = np.dot(weights, mean_returns)
    port_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
    sharpe = (port_return - risk_free_rate) / port_vol
    results[_] = [port_return, port_vol, sharpe]

results_frame = np.array(results)
weight_array = np.array(weight_array)
max_sharpe_idx = np.argmax(results_frame[:, 2])
optimal_weights = weight_array[max_sharpe_idx]

# Monte Carlo simulation
portfolio_values = np.zeros((simulations, years))
for i in range(simulations):
    annual_returns = np.random.multivariate_normal(mean_returns, cov_matrix, years)
    portfolio_returns = np.dot(annual_returns, optimal_weights)
    portfolio_values[i] = initial_investment * np.cumprod(1 + portfolio_returns)

quantiles = np.percentile(portfolio_values, [5, 25, 50, 75, 95], axis=0)
years_range = np.arange(1, years + 1)

# Visualisation
tab1, tab2 = st.tabs(["Portfolio Simulation", "Stress Test"])

with tab1:
    st.subheader("Portfolio Value Projection")
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=quantiles[2], x=years_range, name="Median (50%)", line=dict(color="blue", width=2)))
    fig.add_trace(go.Scatter(y=quantiles[1], x=years_range, fill=None, mode='lines', name="25%-75%", line=dict(color='blue'), opacity=0.3))
    fig.add_trace(go.Scatter(y=quantiles[3], x=years_range, fill='tonexty', mode='lines', name="25%-75%", line=dict(color='blue'), opacity=0.3))
    fig.add_trace(go.Scatter(y=quantiles[0], x=years_range, fill=None, mode='lines', name="5%-95%", line=dict(color='blue'), opacity=0.1))
    fig.add_trace(go.Scatter(y=quantiles[4], x=years_range, fill='tonexty', mode='lines', name="5%-95%", line=dict(color='blue'), opacity=0.1))
    fig.update_layout(title="Portfolio Value Quantiles Over Time", xaxis_title="Year", yaxis_title="Portfolio Value ($)")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Optimal Portfolio Allocation")
    allocation_df = pd.DataFrame({"Ticker": tickers, "Weight": optimal_weights})
    st.dataframe(allocation_df.style.format({"Weight": "{:.2%}"}))

    # Portfolio Metrics
    mean_final_value = np.mean(portfolio_values[:, -1])
    median_final_value = np.median(portfolio_values[:, -1])
    std_final_value = np.std(portfolio_values[:, -1])
    var_5 = np.percentile(portfolio_values[:, -1], 5)
    cvar_5 = np.mean(portfolio_values[portfolio_values[:, -1] <= var_5, -1])
    annualised_returns = (portfolio_values[:, -1] / initial_investment) ** (1/years) - 1
    sharpe_ratio = (annualised_returns.mean() - risk_free_rate) / annualised_returns.std()

    col1, col2, col3 = st.columns(3)
    col1.metric("Expected Annual Return", f"{results_frame[max_sharpe_idx, 0]:.2%}")
    col1.metric("Expected Volatility", f"{results_frame[max_sharpe_idx, 1]:.2%}")
    col2.metric("Sharpe Ratio", f"{results_frame[max_sharpe_idx, 2]:.2f}")
    col2.metric("5% VaR", f"${var_5:,.2f}")
    col3.metric("5% CVaR", f"${cvar_5:,.2f}")
    col3.metric("Mean Final Value", f"${mean_final_value:,.2f}")

with tab2:
    if crisis != "None":
        st.subheader(f"Stress Test: {crisis}")
        start, end = crisis_periods[crisis]
        crisis_data = yf.download(tickers, start=start, end=end)["Close"]
        crisis_returns = crisis_data.pct_change().dropna()
        if len(crisis_returns) == 0:
            st.warning("Not enough data for selected tickers during this crisis period.")
        else:
            port_crisis_returns = crisis_returns @ optimal_weights
            port_crisis_values = initial_investment * np.cumprod(1 + port_crisis_returns)
            crisis_years = np.arange(1, len(port_crisis_values) + 1) / 252

            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=crisis_years, y=port_crisis_values, name="Portfolio Value", line=dict(color="red")))
            fig2.update_layout(title=f"Portfolio Value During {crisis}", xaxis_title="Years (approx.)", yaxis_title="Portfolio Value ($)")
            st.plotly_chart(fig2, use_container_width=True)

            crisis_return = port_crisis_values[-1] / initial_investment - 1
            crisis_drawdown = (port_crisis_values / np.maximum.accumulate(port_crisis_values) - 1).min()
            st.metric("Total Return During Crisis", f"{crisis_return:.2%}")
            st.metric("Max Drawdown During Crisis", f"{crisis_drawdown:.2%}")
    else:
        st.info("Select a crisis period from the sidebar to simulate stress test.")
