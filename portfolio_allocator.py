"""
Portfolio Allocator Module
Implements industry-standard allocation rules and portfolio construction
"""

import pandas as pd
import numpy as np
import os
from helper import calculate_returns, get_asset_metadata

class PortfolioAllocator:
    """Portfolio allocation based on risk tolerance and industry best practices"""
    
    # Industry-standard allocation rules
    ALLOCATION_RULES = {
        'Conservative': {
            'stocks': 0.20,
            'bonds': 0.50,
            'safe': 0.30
        },
        'Moderate': {
            'stocks': 0.60,
            'bonds': 0.35,
            'safe': 0.05
        },
        'Aggressive': {
            'stocks': 0.80,
            'bonds': 0.15,
            'safe': 0.05
        }
    }
    
    def __init__(self, data_dir='Data'):
        self.data_dir = data_dir
        self.stock_data = None
        self.bond_data = None
        self.safe_data = None
        self.stock_returns = None
        self.bond_returns = None
        self.safe_returns = None
        
    def load_all_data(self):
        """Load all asset class data"""
        # Load stocks
        stock_file = os.path.join(self.data_dir, 'high_volume_stocks.csv')
        if os.path.exists(stock_file):
            self.stock_data = pd.read_csv(stock_file, index_col=0, parse_dates=True)
            self.stock_returns = calculate_returns(self.stock_data)
        
        # Load bonds
        bond_file = os.path.join(self.data_dir, 'bonds_data.csv')
        if os.path.exists(bond_file):
            self.bond_data = pd.read_csv(bond_file, index_col=0, parse_dates=True)
            self.bond_returns = calculate_returns(self.bond_data)
        
        # Load safe investments
        safe_file = os.path.join(self.data_dir, 'safe_investments.csv')
        if os.path.exists(safe_file):
            self.safe_data = pd.read_csv(safe_file, index_col=0, parse_dates=True)
            self.safe_returns = calculate_returns(self.safe_data)
        
        return True
    
    def get_allocation(self, tolerance='Moderate', custom_allocation=None):
        """
        Get allocation percentages based on risk tolerance
        
        Parameters:
        - tolerance: 'Conservative', 'Moderate', or 'Aggressive'
        - custom_allocation: Dictionary with custom percentages {'stocks': x, 'bonds': y, 'safe': z}
        
        Returns:
        - Dictionary with allocation percentages
        """
        if custom_allocation:
            # Validate custom allocation
            total = sum(custom_allocation.values())
            if abs(total - 1.0) > 0.01:
                raise ValueError(f"Allocation must sum to 1.0, got {total}")
            return custom_allocation
        
        if tolerance not in self.ALLOCATION_RULES:
            raise ValueError(f"Invalid tolerance: {tolerance}. Must be one of {list(self.ALLOCATION_RULES.keys())}")
        
        return self.ALLOCATION_RULES[tolerance].copy()
    
    def construct_stock_portfolio(self, selected_stocks, equal_weights=True, custom_weights=None):
        """
        Construct stock portfolio from selected stocks
        
        Parameters:
        - selected_stocks: List of stock tickers
        - equal_weights: If True, use equal weights
        - custom_weights: Dictionary of custom weights
        
        Returns:
        - Series of portfolio returns
        """
        if self.stock_returns is None:
            raise ValueError("Stock data not loaded")
        
        # Filter to selected stocks
        available_stocks = [s for s in selected_stocks if s in self.stock_returns.columns]
        if len(available_stocks) == 0:
            raise ValueError("No selected stocks found in data")
        
        portfolio_returns_df = self.stock_returns[available_stocks].copy()
        
        # Set weights
        if custom_weights:
            weights = np.array([custom_weights.get(t, 0) for t in available_stocks])
            weights = weights / weights.sum()
        else:
            weights = np.ones(len(available_stocks)) / len(available_stocks)
        
        # Calculate weighted returns
        portfolio_returns = (portfolio_returns_df * weights).sum(axis=1)
        
        return portfolio_returns
    
    def construct_bond_portfolio(self, equal_weights=True, custom_weights=None):
        """
        Construct bond portfolio
        
        Parameters:
        - equal_weights: If True, use equal weights
        - custom_weights: Dictionary of custom weights
        
        Returns:
        - Series of portfolio returns
        """
        if self.bond_returns is None:
            raise ValueError("Bond data not loaded")
        
        bond_tickers = self.bond_returns.columns.tolist()
        
        # Set weights
        if custom_weights:
            weights = np.array([custom_weights.get(t, 0) for t in bond_tickers])
            weights = weights / weights.sum()
        else:
            weights = np.ones(len(bond_tickers)) / len(bond_tickers)
        
        # Calculate weighted returns
        portfolio_returns = (self.bond_returns * weights).sum(axis=1)
        
        return portfolio_returns
    
    def construct_safe_portfolio(self, equal_weights=True, custom_weights=None):
        """
        Construct safe investments portfolio
        
        Parameters:
        - equal_weights: If True, use equal weights
        - custom_weights: Dictionary of custom weights
        
        Returns:
        - Series of portfolio returns
        """
        if self.safe_returns is None:
            raise ValueError("Safe investments data not loaded")
        
        safe_tickers = self.safe_returns.columns.tolist()
        
        # Set weights
        if custom_weights:
            weights = np.array([custom_weights.get(t, 0) for t in safe_tickers])
            weights = weights / weights.sum()
        else:
            weights = np.ones(len(safe_tickers)) / len(safe_tickers)
        
        # Calculate weighted returns
        portfolio_returns = (self.safe_returns * weights).sum(axis=1)
        
        return portfolio_returns
    
    def construct_full_portfolio(self, selected_stocks, tolerance='Moderate', 
                                 custom_allocation=None, equal_weights=True):
        """
        Construct full portfolio with all asset classes
        
        Parameters:
        - selected_stocks: List of selected stock tickers
        - tolerance: Risk tolerance level
        - custom_allocation: Custom allocation percentages
        - equal_weights: Use equal weights within each asset class
        
        Returns:
        - Dictionary with portfolio components and combined returns
        """
        # Get allocation
        allocation = self.get_allocation(tolerance, custom_allocation)
        
        # Construct each component
        stock_returns = self.construct_stock_portfolio(selected_stocks, equal_weights=equal_weights)
        bond_returns = self.construct_bond_portfolio(equal_weights=equal_weights)
        safe_returns = self.construct_safe_portfolio(equal_weights=equal_weights)
        
        # Align dates
        common_dates = stock_returns.index.intersection(bond_returns.index).intersection(safe_returns.index)
        
        stock_aligned = stock_returns.loc[common_dates]
        bond_aligned = bond_returns.loc[common_dates]
        safe_aligned = safe_returns.loc[common_dates]
        
        # Combine with allocation weights
        portfolio_returns = (
            stock_aligned * allocation['stocks'] +
            bond_aligned * allocation['bonds'] +
            safe_aligned * allocation['safe']
        )
        
        return {
            'portfolio_returns': portfolio_returns,
            'stock_returns': stock_aligned,
            'bond_returns': bond_aligned,
            'safe_returns': safe_aligned,
            'allocation': allocation,
            'components': {
                'stocks': {
                    'returns': stock_aligned,
                    'weight': allocation['stocks'],
                    'tickers': selected_stocks
                },
                'bonds': {
                    'returns': bond_aligned,
                    'weight': allocation['bonds'],
                    'tickers': self.bond_returns.columns.tolist() if self.bond_returns is not None else []
                },
                'safe': {
                    'returns': safe_aligned,
                    'weight': allocation['safe'],
                    'tickers': self.safe_returns.columns.tolist() if self.safe_returns is not None else []
                }
            }
        }
    
    def calculate_portfolio_metrics(self, portfolio_returns):
        """
        Calculate comprehensive portfolio metrics
        
        Parameters:
        - portfolio_returns: Series of portfolio returns
        
        Returns:
        - Dictionary with metrics
        """
        if len(portfolio_returns) == 0:
            return None
        
        # Basic metrics
        annual_return = portfolio_returns.mean() * 252
        annual_vol = portfolio_returns.std() * np.sqrt(252)
        total_return = (1 + portfolio_returns).prod() - 1
        
        # Sharpe ratio (assuming 2% risk-free rate)
        risk_free_rate = 0.02
        excess_returns = portfolio_returns - (risk_free_rate / 252)
        sharpe_ratio = np.sqrt(252) * excess_returns.mean() / portfolio_returns.std() if portfolio_returns.std() > 0 else 0
        
        # Drawdown
        cumulative = (1 + portfolio_returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min()
        
        # Win rate
        win_rate = (portfolio_returns > 0).sum() / len(portfolio_returns)
        
        return {
            'annual_return': annual_return,
            'annual_volatility': annual_vol,
            'total_return': total_return,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'cumulative_returns': cumulative
        }

if __name__ == "__main__":
    # Example usage
    allocator = PortfolioAllocator()
    allocator.load_all_data()
    
    # Example: Construct portfolio with sample stocks
    # This would typically come from the optimizer
    sample_stocks = allocator.stock_returns.columns[:10].tolist() if allocator.stock_returns is not None else []
    
    if sample_stocks:
        portfolio = allocator.construct_full_portfolio(
            selected_stocks=sample_stocks,
            tolerance='Moderate'
        )
        
        metrics = allocator.calculate_portfolio_metrics(portfolio['portfolio_returns'])
        
        print("Portfolio Allocation:")
        print(portfolio['allocation'])
        print("\nPortfolio Metrics:")
        for key, value in metrics.items():
            if key != 'cumulative_returns':
                print(f"  {key}: {value:.4f}")

