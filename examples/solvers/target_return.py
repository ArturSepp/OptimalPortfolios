"""Can the allocation meet a yield floor and still favour momentum?

Run: python -m examples.solvers.target_return --sample
The one-date case caps annual volatility at 6.5% and each asset at 15%.
Check the yield alongside the invested weight. The rolling case has different limits.
Omit the flag to run the Yahoo-backed rolling report.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import qis as qis
from examples.solvers import one_date
from enum import Enum
import sys
from typing import Tuple

from optimalportfolios import (Constraints, compute_portfolio_vol,
                               wrapper_maximise_alpha_with_target_return,
                               rolling_maximise_alpha_with_target_return,
                               EwmaCovarEstimator)


def run_bonds_etf_optimal_portfolio(
    prices: pd.DataFrame,
    yields: pd.DataFrame,
    target_returns: pd.Series,
    time_period: qis.TimePeriod = qis.TimePeriod('31Jan2008', '19Jul2024'),
) -> pd.DataFrame:
    """Use 52-week filtered momentum and supplied yields to choose monthly targets."""
    weekly = qis.to_returns(prices, freq='W-WED', is_log_returns=False)
    momentum = qis.compute_ewm_long_short_filtered_ra_returns(
        returns=weekly, vol_span=52, long_span=52, short_span=None, weight_lag=0, warmup_period=52,
    )
    alphas = qis.df_to_cross_sectional_score(df=momentum)

    constraints = Constraints(is_long_only=True,
                               min_weights=pd.Series(0.0, index=prices.columns),
                               max_weights=pd.Series(0.20, index=prices.columns),
                               max_exposure=1.0,
                               min_exposure=0.5,
                               turnover_constraint=0.50  # gross turnover limit
                               )

    ewma_covar_estimator = EwmaCovarEstimator(rebalancing_freq='ME',
                                              returns_freq='W-WED',
                                              span=52,
                                              is_apply_vol_normalised_returns=False)
    covar_dict = ewma_covar_estimator.fit_rolling_covars(prices=prices, time_period=time_period)

    weights = rolling_maximise_alpha_with_target_return(prices=prices,
                                                        alphas=alphas,
                                                        yields=yields,
                                                        target_returns=target_returns,
                                                        constraints=constraints,
                                                        covar_dict=covar_dict)
    return weights


def compute_dividend_rolling_1y(dividend: pd.Series):
    """Annualise the sum of the last three monthly distribution observations."""
    rolling_1y = 4.0 * dividend.asfreq('ME', method='ffill').fillna(0.0).rolling(3).sum()
    return rolling_1y


def fetch_benchmark_universe_data() -> Tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series
]:
    """
    define custom universe with asset class grouping
    """
    import yfinance as yf

    universe_data = dict(
        TLT='Tresuries',
        IEF='Tresuries',
        SHY='Tresuries',
        TFLO='Tresuries',  # floating ust
        TIP='TIPS',
        STIP='TIPS',  # 0-5 y tips
        LQD='IG',
        IGSB='IG',  # 1-5y corporates
        FLOT='IG',  # corporate float
        MUB='Munies/MBS',
        MBB='Munies/MBS',
        HYG='HighYield',
        SHYG='HighYield',  # 0-5y HY
        FALN='HighYield',  # fallen angels
        EMB='EM',
        EMHY='EM',  # em hy
        ICVT='Hybrid'  # converts
        # PFF='Hybrid'  # preferds
    )
    yield_deflators = dict(TIP=0.75, STIP=0.75)  # tips pay income distribution

    tickers = list(universe_data.keys())
    group_data = pd.Series(universe_data)  # for portfolio report
    prices = yf.download(
        tickers=tickers, start="2003-12-31", end=None, ignore_tz=True, auto_adjust=True
    )['Close'][tickers]
    prices = prices.asfreq('B', method='ffill')

    dividends = {}
    yields = {}  # Annualise the last three monthly distributions.
    for ticker in tickers:
        dividend = yf.Ticker(ticker).dividends
        dividend.index = dividend.index.tz_localize(None)  # remove hours and tz
        dividends[ticker] = dividend
        rolling_1y = compute_dividend_rolling_1y(dividend=dividend)
        if ticker in yield_deflators.keys():
            rolling_1y = yield_deflators[ticker] * rolling_1y
        yields[ticker] = rolling_1y.divide(
            prices[ticker].reindex(index=rolling_1y.index, method='ffill')
        )
    dividends = pd.DataFrame.from_dict(dividends, orient='columns')
    yields = pd.DataFrame.from_dict(yields, orient='columns').fillna(0.0)

    benchmarks = ['AGG']
    benchmark_prices = yf.download(
        tickers=benchmarks, start="2003-12-31", end=None, ignore_tz=True, auto_adjust=True
    )['Close']
    target_returns = (
        yf.download('^IRX', start="2003-12-31", end=None, ignore_tz=True, auto_adjust=True)[
            'Close'
        ].dropna()
        / 100.0
    )
    target_returns = (
        target_returns.iloc[:, 0].reindex(index=prices.index).ffill().rename('Target return')
    )
    return prices, benchmark_prices, dividends, yields, target_returns, group_data


class Locals(Enum):
    """Local diagnostic scenarios ``run_local`` can run."""
    ILLUSTRATE_INPUT_DATA = 1
    ONE_STEP_OPTIMISATION = 2
    ROLLING_OPTIMISATION = 3


def run_local(local: Locals, *, sample=False):
    """Use fixed synthetic inputs for the sample or download the live example data."""
    if __name__ == '__main__' and len(sys.argv) > 1:
        local, sample = one_date.solver_options(Locals, __doc__)
    import optimalportfolios.local_path as lp

    if sample:
        if local != Locals.ONE_STEP_OPTIMISATION:
            raise ValueError("The sample demonstrates one decision date")
        print("Synthetic one-date example.", (__doc__ or "Allocation").splitlines()[0])
        prices = one_date.sample_data().prices
        # Illustrative annual income rates for the ten synthetic assets.
        last = pd.Series(np.linspace(.025, .055, len(prices.columns)), index=prices.columns)
        yields = last.to_frame().T
        target_returns = pd.Series([.03])  # plus 1 percentage point in the one-date solve
    else:
        prices, benchmark_prices, dividends, yields, target_returns, group_data = (
            fetch_benchmark_universe_data()
        )

    if local == Locals.ILLUSTRATE_INPUT_DATA:
        with sns.axes_style('darkgrid'):
            fig, axs = plt.subplots(2, 1, figsize=(14, 12), constrained_layout=True)
            qis.plot_prices_with_dd(prices=prices, axs=axs)

            fig, axs = plt.subplots(2, 1, figsize=(14, 12), constrained_layout=True)
            qis.plot_time_series(df=dividends, title='Dividends', ax=axs[0])
            yields = pd.concat(
                [target_returns.reindex(index=yields.index, method='ffill'), yields], axis=1
            )
            qis.plot_time_series(df=yields, title='Yields', var_format='{:,.2%}', ax=axs[1])
        plt.show()

    elif local == Locals.ONE_STEP_OPTIMISATION:
        # optimise using last available universe as inputs
        returns = qis.to_returns(prices, freq='W-WED', is_log_returns=True)
        pd_covar = pd.DataFrame(52.0 * qis.compute_masked_covar_corr(data=returns, is_covar=True),
                                index=prices.columns, columns=prices.columns)
        last_yields = yields.iloc[-1, :]
        target_return = target_returns.iloc[-1] + 0.01
        momentum_1y = prices.divide(prices.shift(260)) - 1.0
        alphas = qis.df_to_cross_sectional_score(df=momentum_1y.iloc[-1, :])
        constraints = Constraints(is_long_only=True,
                                   min_weights=pd.Series(0.0, index=prices.columns),
                                   max_weights=pd.Series(0.15, index=prices.columns),
                                   max_target_portfolio_vol_an=0.065,
                                   max_exposure=1.0,
                                   min_exposure=0.5
                                   )

        weights, outcome = wrapper_maximise_alpha_with_target_return(
            pd_covar=pd_covar, alphas=alphas, yields=last_yields,
            target_return=target_return, constraints=constraints,
        )
        one_date.check_outcome(outcome)
        print(pd.DataFrame({"weight %": 100 * weights, "yield %": 100 * last_yields,
                            "score": alphas}).round(3).to_string())
        print(f"Invested {weights.sum():.2%}, annual volatility "
              f"{compute_portfolio_vol(covar=pd_covar, weights=weights):.2%}")
        print(f"Portfolio yield {weights.dot(last_yields):.2%}, floor {target_return:.2%}")
        if not sample:
            qis.plot_heatmap(df=pd.DataFrame(qis.compute_masked_covar_corr(
                data=returns, is_covar=False), index=prices.columns, columns=prices.columns))
            qis.plot_bars(df=weights)
            plt.show()
        return weights

    elif local == Locals.ROLLING_OPTIMISATION:
        # optimise using last available universe as inputs
        time_period = qis.TimePeriod('31Dec2016', '31Dec2025')
        weights = run_bonds_etf_optimal_portfolio(prices=prices,
                                                  yields=yields,
                                                  target_returns=target_returns+0.005,
                                                  time_period=time_period)
        print(f"{len(weights)} decisions. Last invested weight {weights.iloc[-1].sum():.2%}")
        print(weights.iloc[-1].mul(100).round(2).to_string())
        portfolio_data = qis.backtest_model_portfolio(prices=prices,
                                                      weights=weights,
                                                      rebalancing_costs=0.0000,
                                                      weight_implementation_lag=1,
                                                      ticker="Optimal Portfolio")
        portfolio_data.set_group_data(group_data=group_data)
        kwargs = qis.fetch_default_report_kwargs(time_period=time_period, add_rates_data=True)
        figs = qis.generate_strategy_factsheet(portfolio_data=portfolio_data,
                                               benchmark_prices=benchmark_prices,
                                               time_period=time_period,
                                               add_grouped_exposures=False,
                                               add_grouped_cum_pnl=False,
                                               **kwargs)
        qis.save_figs_to_pdf(figs=figs,
                             file_name="target return portfolio", orientation='landscape',
                             local_path=lp.get_output_path())


if __name__ == '__main__':
    run_local(local=Locals.ROLLING_OPTIMISATION)
