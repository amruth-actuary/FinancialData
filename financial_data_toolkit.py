"""
Financial Data Toolkit

This module provides a set of functions to fetch, analyze, and visualize
financial data from sources like Yahoo Finance, FRED (Federal Reserve
Economic Data), and etfdb.com (via etfpy).

Designed to be used as a callable toolkit by an AI agent or in analysis scripts.

Core Dependencies:
- yfinance
- pandas
- numpy
- matplotlib
- seaborn
- pandas_datareader
- etfpy
"""

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas_datareader.data as web
from datetime import datetime
from typing import List, Dict, Union, Optional

# --- 1. Data Fetching Functions (Yahoo Finance & FRED) ---

def get_price_history(
    tickers: Union[str, List[str]],
    start_date: str,
    end_date: str,
    interval: str = '1d'
) -> Optional[pd.DataFrame]:
    """
    Fetches historical price data (OHLCV) for one or more tickers from Yahoo Finance.

    :param tickers: A single ticker string (e.g., 'AAPL') or a list of tickers.
    :param start_date: Start date in 'YYYY-MM-DD' format.
    :param end_date: End date in 'YYYY-MM-DD' format.
    :param interval: Data interval (e.g., '1d', '1wk', '1mo', '1h').
    :return: A pandas DataFrame with the data, or None if fetching fails.
    """
    try:
        data = yf.download(tickers, start=start_date, end=end_date, interval=interval)
        if data.empty:
            print(f"Error: No data found for ticker(s) {tickers} in the given date range.")
            return None
        # Adjust column headers if only one ticker is fetched
        if isinstance(tickers, str):
            data.columns = [col.capitalize() for col in data.columns]
        return data
    except Exception as e:
        print(f"Error fetching price history for {tickers}: {e}")
        return None

def get_asset_info(ticker: str) -> Optional[Dict]:
    """
    Fetches fundamental information (metadata) for a single ticker from Yahoo Finance.

    :param ticker: The ticker symbol (e.g., 'MSFT').
    :return: A dictionary containing asset info (sector, industry, summary, etc.), or None.
    """
    try:
        asset = yf.Ticker(ticker)
        info = asset.info
        if not info or 'shortName' not in info:
            print(f"Error: Could not find info for ticker {ticker}.")
            return None
        return info
    except Exception as e:
        print(f"Error fetching info for {ticker}: {e}")
        return None

def get_financial_statements(ticker: str, statement_type: str = 'financials') -> Optional[pd.DataFrame]:
    """
    Fetches financial statements (Income Statement, Balance Sheet, Cash Flow) from Yahoo Finance.

    :param ticker: The ticker symbol.
    :param statement_type: 'financials' (Income), 'balance_sheet', or 'cashflow'.
    :return: A DataFrame of the requested statement, or None.
    """
    try:
        asset = yf.Ticker(ticker)
        if statement_type == 'financials':
            return asset.financials
        elif statement_type == 'balance_sheet':
            return asset.balance_sheet
        elif statement_type == 'cashflow':
            return asset.cashflow
        else:
            print(f"Error: Invalid statement_type. Choose 'financials', 'balance_sheet', or 'cashflow'.")
            return None
    except Exception as e:
        print(f"Error fetching {statement_type} for {ticker}: {e}")
        return None

def get_macro_data(
    indicator_codes: Union[str, List[str]],
    start_date: str,
    end_date: str,
    source: str = 'fred'
) -> Optional[pd.DataFrame]:
    """
    Fetches macroeconomic data from FRED.

    Common FRED codes:
    - 'DGS10': 10-Year Treasury Yield
    - 'T10Y2Y': 10-2 Year Treasury Spread
    - 'CPIAUCSL': Consumer Price Index (Inflation)
    - 'UNRATE': Unemployment Rate
    - 'GDP': Gross Domestic Product

    :param indicator_codes: A single FRED code string or a list of codes.
    :param start_date: Start date in 'YYYY-MM-DD' format.
    :param end_date: End date in 'YYYY-MM-DD' format.
    :param source: Data source (default is 'fred').
    :return: A DataFrame with the macroeconomic data, or None.
    """
    try:
        data = web.DataReader(indicator_codes, source, start_date, end_date)
        if data.empty:
            print(f"Error: No data found for FRED code(s) {indicator_codes}.")
            return None
        return data
    except Exception as e:
        print(f"Error fetching macro data for {indicator_codes}: {e}")
        return None

# --- 2. ETF-Specific Functions (etfpy) ---
# This section requires the 'etfpy' library.
try:
    from etfpy import ETF, get_available_etfs_list
except ImportError:
    print("Warning: 'etfpy' library not found. ETF-specific functions will not be available.")
    print("Please install it via pip: pip install etfpy")
    ETF = None # Set to None to allow script to load

def get_etf_metadata(ticker: str) -> Optional[Dict]:
    """
    Fetches detailed ETF metadata (AUM, expense ratio, etc.) using etfpy.

    :param ticker: The ETF ticker symbol (e.g., 'SPY').
    :return: A dictionary of metadata, or None.
    """
    if ETF is None:
        print("Error: etfpy is not installed.")
        return None
    try:
        etf_data = ETF(ticker)
        return etf_data.info
    except Exception as e:
        print(f"Error fetching ETF metadata for {ticker}: {e}")
        return None

def get_etf_holdings(ticker: str) -> Optional[pd.DataFrame]:
    """
    Fetches the top holdings for an ETF using etfpy.

    :param ticker: The ETF ticker symbol (e.g., 'QQQ').
    :return: A pandas DataFrame of the ETF's holdings, or None.
    """
    if ETF is None:
        print("Error: etfpy is not installed.")
        return None
    try:
        etf_data = ETF(ticker)
        holdings_list = etf_data.holdings
        if not holdings_list:
            print(f"Error: No holdings data found for {ticker}.")
            return None
        return pd.DataFrame(holdings_list)
    except Exception as e:
        print(f"Error fetching ETF holdings for {ticker}: {e}")
        return None

def get_etf_sector_weights(ticker: str) -> Optional[pd.DataFrame]:
    """
    Fetches the sector weightings for an ETF using etfpy.

    :param ticker: The ETF ticker symbol (e.g., 'XLK').
    :return: A pandas DataFrame of the ETF's sector weights, or None.
    """
    if ETF is None:
        print("Error: etfpy is not installed.")
        return None
    try:
        etf_data = ETF(ticker)
        # .to_tabular() creates a helper object, .exposure_by_sector is a DataFrame
        sector_data = etf_data.to_tabular().exposure_by_sector
        if sector_data.empty:
            print(f"Error: No sector weight data found for {ticker}.")
            return None
        return sector_data
    except Exception as e:
        print(f"Error fetching ETF sector weights for {ticker}: {e}")
        return None


# --- 3. Data Analysis Functions ---

def calculate_returns(prices: pd.DataFrame, column: str = 'Adj Close') -> Optional[pd.DataFrame]:
    """
    Calculates daily percentage returns from a price DataFrame.

    :param prices: DataFrame containing price history.
    :param column: The price column to use for calculation.
    :return: A DataFrame or Series of daily returns, or None.
    """
    if prices is None:
        return None
        
    try:
        # Handle multi-ticker DataFrame
        if isinstance(prices.columns, pd.MultiIndex):
            if column in prices.columns.levels[0]:
                returns = prices[column].pct_change().dropna()
            else:
                print(f"Error: Column '{column}' not in DataFrame. Using 'Adj Close'.")
                returns = prices['Adj Close'].pct_change().dropna()
        # Handle single-ticker DataFrame
        else:
            if column in prices.columns:
                 returns = prices[column].pct_change().dropna()
            else:
                print(f"Error: Column '{column}' not in DataFrame. Trying 'Close'.")
                returns = prices['Close'].pct_change().dropna()
        
        return returns
    except Exception as e:
        print(f"Error calculating returns: {e}")
        return None

def calculate_basic_statistics(returns: Union[pd.Series, pd.DataFrame]) -> Optional[pd.DataFrame]:
    """
    Calculates basic descriptive statistics for a returns series or DataFrame.

    :param returns: A Series (single asset) or DataFrame (multiple assets) of returns.
    :return: A DataFrame containing key statistics.
    """
    if returns is None:
        return None

    try:
        annualized_vol = returns.std() * np.sqrt(252)
        annualized_mean_return = returns.mean() * 252
        sharpe_ratio = annualized_mean_return / annualized_vol
        
        stats = pd.DataFrame({
            'Mean Daily Return': returns.mean(),
            'Std Dev Daily Return': returns.std(),
            'Annualized Mean Return': annualized_mean_return,
            'Annualized Volatility': annualized_vol,
            'Sharpe Ratio (Rf=0)': sharpe_ratio
        })
        
        stats['Skew'] = returns.skew()
        stats['Kurtosis'] = returns.kurt()
        
        return stats.transpose()
    except Exception as e:
        print(f"Error calculating statistics: {e}")
        return None

def calculate_correlation_matrix(returns: pd.DataFrame) -> Optional[pd.DataFrame]:
    """
    Calculates the correlation matrix for a DataFrame of asset returns.

    :param returns: A DataFrame where each column is an asset's returns.
    :return: A DataFrame representing the correlation matrix, or None.
    """
    if returns is None or not isinstance(returns, pd.DataFrame):
        print("Error: Correlation requires a DataFrame of returns.")
        return None
    try:
        return returns.corr()
    except Exception as e:
        print(f"Error calculating correlation: {e}")
        return None

def calculate_moving_averages(prices: pd.DataFrame, windows: List[int], column: str = 'Adj Close') -> Optional[pd.DataFrame]:
    """
    Calculates moving averages for a given price series.

    :param prices: DataFrame of price history (single ticker).
    :param windows: A list of window lengths (e.g., [20, 50, 200]).
    :param column: The price column to use (e.g., 'Close', 'Adj Close').
    :return: A DataFrame with the original price and its MAs, or None.
    """
    if prices is None:
        return None
    
    if isinstance(prices.columns, pd.MultiIndex):
        print("Error: Moving averages function works best with single-ticker data.")
        return None
        
    try:
        if column not in prices.columns:
            column = 'Close' # Default fallback
            
        ma_data = pd.DataFrame(index=prices.index)
        ma_data[column] = prices[column]
        
        for w in windows:
            ma_data[f'MA_{w}'] = prices[column].rolling(window=w).mean()
            
        return ma_data.dropna()
    except Exception as e:
        print(f"Error calculating moving averages: {e}")
        return None

# --- 4. Visualization Functions ---

def plot_price_history(
    data: pd.DataFrame,
    title: str = 'Price History',
    ylabel: str = 'Price (USD)',
    save_path: Optional[str] = None
) -> None:
    """
    Plots the price history of one or more assets.

    :param data: DataFrame of price history. Can be single or multi-ticker.
    :param title: The title for the chart.
    :param ylabel: The label for the y-axis.
    :param save_path: File path to save the plot (e.g., 'plot.png'). If None, shows plot.
    """
    if data is None:
        print("Cannot plot: Data is None.")
        return

    plt.figure(figsize=(14, 7))
    
    if isinstance(data.columns, pd.MultiIndex):
        data['Adj Close'].plot()
        plt.legend(data['Adj Close'].columns)
    else:
        col_to_plot = 'Adj Close' if 'Adj Close' in data.columns else 'Close'
        data[col_to_plot].plot()
        
    plt.title(title)
    plt.ylabel(ylabel)
    plt.xlabel('Date')
    plt.grid(True)
    
    if save_path:
        plt.savefig(save_path)
        print(f"Plot saved to {save_path}")
    else:
        plt.show()
    plt.close()

def plot_correlation_heatmap(
    corr_matrix: pd.DataFrame,
    title: str = 'Asset Correlation Heatmap',
    save_path: Optional[str] = None
) -> None:
    """
Plots a heatmap of the given correlation matrix.
    """
    if corr_matrix is None:
        print("Cannot plot: Correlation matrix is None.")
        return

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        corr_matrix,
        annot=True,
        cmap='coolwarm',
        fmt='.2f',
        linewidths=0.5
    )
    plt.title(title)
    
    if save_path:
        plt.savefig(save_path)
        print(f"Plot saved to {save_path}")
    else:
        plt.show()
    plt.close()

def plot_moving_averages(
    ma_data: pd.DataFrame,
    title: str = 'Price with Moving Averages',
    save_path: Optional[str] = None
) -> None:
    """
    Plots price with its moving averages.
    """
    if ma_data is None:
        print("Cannot plot: Moving average data is None.")
        return

    plt.figure(figsize=(14, 7))
    ma_data.plot(ax=plt.gca()) # Plot all columns on the same axes
    plt.title(title)
    plt.ylabel('Price (USD)')
    plt.xlabel('Date')
    plt.legend()
    plt.grid(True)
    
    if save_path:
        plt.savefig(save_path)
        print(f"Plot saved to {save_path}")
    else:
        plt.show()
    plt.close()


# --- 5. Main Execution Block (Example Usage) ---

if __name__ == "__main__":
    """
    This block runs only when the script is executed directly.
    It serves as a demonstration of how to use the toolkit functions.
    """
    
    print("--- Running Financial Toolkit Demonstration ---")
    
    # 1. Define parameters
    etf_ticker = 'SPY' # Using SPY for ETF examples
    start_date = '2023-01-01'
    end_date = datetime.now().strftime('%Y-%m-%d')
    
    # 2. ETF-specific data (etfpy)
    if ETF is not None:
        print(f"\nFetching ETF metadata for {etf_ticker}...")
        metadata = get_etf_metadata(etf_ticker)
        if metadata:
            print(f"--- Metadata for {etf_ticker} ---")
            print(f"AUM: {metadata.get('AUM', 'N/A')}")
            print(f"Expense Ratio: {metadata.get('Expense Ratio', 'N/A')}")
            print(f"Asset Class: {metadata.get('Asset Class', 'N/A')}")
            
        print(f"\nFetching ETF holdings for {etf_ticker}...")
        holdings = get_etf_holdings(etf_ticker)
        if holdings is not None:
            print(f"--- Top 5 Holdings for {etf_ticker} ---")
            print(holdings.head())

        print(f"\nFetching ETF sector weights for {etf_ticker}...")
        sectors = get_etf_sector_weights(etf_ticker)
        if sectors is not None:
            print(f"--- Sector Weights for {etf_ticker} ---")
            print(sectors)
    else:
        print("\nSkipping ETF-specific demonstrations because 'etfpy' is not installed.")

    # 3. Price History and Analysis (yfinance)
    print(f"\nFetching price history for {etf_ticker}...")
    prices = get_price_history(etf_ticker, start_date, end_date)
    
    if prices is not None:
        print("\nCalculating returns...")
        returns = calculate_returns(prices)
        
        if returns is not None:
            print("\nCalculating basic statistics...")
            stats = calculate_basic_statistics(returns)
            print(stats)
            
        print("\nCalculating moving averages...")
        ma_data = calculate_moving_averages(prices, windows=[50, 200])
        
        print("\nGenerating MA plot...")
        plot_moving_averages(
            ma_data,
            title=f'{etf_ticker} Price with 50 & 200-Day MAs',
            save_path='etf_ma_plot.png'
        )

    print("\n--- Demonstration Complete ---")
