Private Hedging Risk and Market Stability

The effects of dealer gamma and delta hedging in an agent-based market.

Financial Mathematics project. Team: Leon Kuligin, Vladimir Iakimenko.

HYPOTHESES.txt: hypotheses, registered before the experiments to avoid changes mid research
model.py: the market; fundamentalists and chartists with the demand rules of Franke and Westerhoff (2012), chartists entering and leaving the market by Kirman recruitment, noise traders, option end-users holding one-month calls and puts written by the dealers; dealers delta-hedge with Black-Scholes and the price clears with their hedge demand evaluated at the clearing price; dealers forecast volatility with GARCH(1,1), price and hedge at the Leland volatility, pay proportional costs and rehedge every h steps
data.py: S&P 500 returns and their moments, GARCH(1,1) by maximum likelihood, block bootstrap
calibrate.py: method of simulated moments over a grid, writes results/calibration.csv
experiments.py: replications on common random numbers (control, short and long gamma share a seed), writes results/h1.csv, kappa.csv
inference.py: paired t, Wilcoxon signed-rank, Spearman with bootstrap intervals, OLS with HC1 errors, Holm
analysis.ipynb: stylized facts of the data, GARCH estimates, calibration, GARCH persistence and leverage effect of simulated returns

Data: S&P 500 index (^GSPC), daily closes from Yahoo Finance as distributed with the course, data/stockdata.csv, 2007-01-03 to 2016-03-01.

    pip install -r requirements.txt
    python calibrate.py
    python experiments.py
