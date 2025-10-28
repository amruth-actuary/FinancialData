# FinancialData
Fetch Financial Data

This is a python module named financial_data_toolkit.py.

Module Functions:

get_price_history(tickers, start_date, end_date): Fetches price data from Yahoo Finance.

get_asset_info(ticker): Gets company info from Yahoo Finance.

get_financial_statements(ticker, statement_type): Gets financials from Yahoo Finance.

get_macro_data(indicator_codes, start_date, end_date): Fetches FRED data.

get_etf_metadata(ticker): Gets ETF info (AUM, expense ratio) from etfpy.

get_etf_holdings(ticker): Gets ETF top holdings as a DataFrame from etfpy.

get_etf_sector_weights(ticker): Gets ETF sector weights as a DataFrame from etfpy.

calculate_returns(prices): Calculates daily returns.

calculate_basic_statistics(returns): Gets stats like Sharpe ratio, volatility.

calculate_correlation_matrix(returns): Gets correlation matrix.

plot_price_history(data, title, save_path): Saves a line chart.

plot_correlation_heatmap(corr_matrix, title, save_path): Saves a heatmap.

plot_moving_averages(ma_data, title, save_path): Saves an MA chart.
