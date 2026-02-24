# Portfolio Optimization Engine

A production-grade portfolio optimization framework implementing mean-variance, CVaR, Hierarchical Risk Parity, mixed-integer optimization, Merton stochastic control, rolling backtests, PCA factor analysis, stress testing, and transformer-based return prediction.

## Features

### Optimization Strategies
- Markowitz mean-variance with efficient frontier and tangency portfolio
- CVaR (Conditional Value-at-Risk) tail-risk optimization via Rockafellar-Uryasev
- Hierarchical Risk Parity (HRP) with dendrogram visualization
- Mixed-integer optimization with cardinality and minimum position constraints
- Risk Parity allocation

### Risk Analytics
- Ledoit-Wolf covariance shrinkage for robust estimation
- PCA factor decomposition (scree plot, factor loadings, biplot)
- Stress testing across 5 market scenarios (crash, tech selloff, rate shock)
- Correlation heatmap with marginal risk contribution decomposition
- Performance metrics: Sharpe, Sortino, Maximum Drawdown, Calmar ratio

### Simulations
- Monte Carlo simulation (10,000 random portfolios)
- Merton continuous-time stochastic optimal control (vectorized)
- Kelly criterion comparison across risk aversion levels
- Rolling window backtest with monthly rebalancing

### Machine Learning
- Multi-asset transformer for return prediction (PyTorch)
- Dynamic portfolio allocation from transformer predictions

### Visualization
- Publication-quality matplotlib plots with dark theme
- Interactive Plotly efficient frontier (hover for weights, HTML export)
- Seaborn correlation heatmaps and stress test matrices

## Quick Start

```bash
pip install -r requirements.txt
python build.py
```

This generates `portfolio_optimization.ipynb`. Open it in Jupyter and run all cells.

## Requirements

- Python 3.9+
- NumPy, SciPy, Pandas, Matplotlib, Seaborn (core stack)
- CVXPY (convex optimization solver)
- scikit-learn (Ledoit-Wolf shrinkage, PCA)
- yfinance (real market data)
- Plotly (interactive charts)
- PyTorch (transformer model)

## Project Structure

```
portfolio_optimizer/
  build.py                       # Generates the notebook programmatically
  portfolio_optimization.ipynb   # Generated Jupyter notebook (25 cells)
  requirements.txt               # Python dependencies
  LICENSE                        # MIT License
```

## Data

The notebook downloads daily closing prices for 10 major US equities (AAPL, MSFT, GOOGL, AMZN, META, NVDA, TSLA, JPM, JNJ, V) from Yahoo Finance. If the download fails, it gracefully falls back to synthetic returns with realistic correlation structure.

## License

MIT
