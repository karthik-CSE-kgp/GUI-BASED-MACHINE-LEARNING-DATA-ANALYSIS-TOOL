"""
Data Analysis Utilities

This module provides utility functions for analyzing and summarizing datasets.
"""

from typing import Dict, Any, List, Tuple
import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


class DataAnalyzer:
    """Utility class for analyzing pandas DataFrames"""
    
    @staticmethod
    def get_basic_info(df: pd.DataFrame) -> Dict[str, Any]:
        """
        Get basic information about a DataFrame
        
        Args:
            df: DataFrame to analyze
            
        Returns:
            Dictionary containing basic statistics
        """
        if df is None or df.empty:
            return {}
        
        try:
            info = {
                'rows': df.shape[0],
                'columns': df.shape[1],
                'memory_usage_kb': df.memory_usage(deep=True).sum() / 1024,
                'missing_values': df.isnull().sum().sum(),
                'missing_percentage': (df.isnull().sum().sum() / (df.shape[0] * df.shape[1])) * 100,
                'duplicate_rows': df.duplicated().sum(),
                'numeric_columns': len(df.select_dtypes(include=[np.number]).columns),
                'categorical_columns': len(df.select_dtypes(include=['object', 'category']).columns),
                'datetime_columns': len(df.select_dtypes(include=['datetime64']).columns)
            }
            
            return info
            
        except Exception as e:
            logger.error(f"Error analyzing DataFrame: {e}")
            return {}
    
    @staticmethod
    def get_column_info(df: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Get detailed information about each column
        
        Args:
            df: DataFrame to analyze
            
        Returns:
            List of dictionaries with column information
        """
        if df is None or df.empty:
            return []
        
        column_info = []
        
        try:
            for col in df.columns:
                col_data = df[col]
                
                info = {
                    'name': col,
                    'dtype': str(col_data.dtype),
                    'non_null_count': col_data.count(),
                    'null_count': col_data.isnull().sum(),
                    'null_percentage': (col_data.isnull().sum() / len(col_data)) * 100,
                    'unique_values': col_data.nunique(),
                }
                
                # Add type-specific information
                if col_data.dtype in ['int64', 'float64', 'int32', 'float32']:
                    # Numeric column
                    info.update({
                        'min_value': col_data.min() if col_data.count() > 0 else None,
                        'max_value': col_data.max() if col_data.count() > 0 else None,
                        'mean': col_data.mean() if col_data.count() > 0 else None,
                        'std': col_data.std() if col_data.count() > 0 else None,
                        'median': col_data.median() if col_data.count() > 0 else None,
                    })
                elif col_data.dtype == 'object':
                    # String/categorical column
                    if col_data.count() > 0:
                        value_counts = col_data.value_counts()
                        info.update({
                            'most_frequent': value_counts.index[0] if len(value_counts) > 0 else None,
                            'most_frequent_count': value_counts.iloc[0] if len(value_counts) > 0 else None,
                            'sample_values': col_data.dropna().unique()[:5].tolist() if col_data.count() > 0 else []
                        })
                
                column_info.append(info)
                
        except Exception as e:
            logger.error(f"Error getting column info: {e}")
        
        return column_info
    
    @staticmethod
    def get_summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
        """
        Get summary statistics for numeric columns
        
        Args:
            df: DataFrame to analyze
            
        Returns:
            DataFrame with summary statistics
        """
        if df is None or df.empty:
            return pd.DataFrame()
        
        try:
            numeric_df = df.select_dtypes(include=[np.number])
            if numeric_df.empty:
                return pd.DataFrame()
            
            return numeric_df.describe()
            
        except Exception as e:
            logger.error(f"Error getting summary statistics: {e}")
            return pd.DataFrame()
    
    @staticmethod
    def detect_data_quality_issues(df: pd.DataFrame) -> Dict[str, Any]:
        """
        Detect potential data quality issues
        
        Args:
            df: DataFrame to analyze
            
        Returns:
            Dictionary with detected issues
        """
        if df is None or df.empty:
            return {'issues': ['DataFrame is empty or None']}
        
        issues = []
        warnings = []
        
        try:
            # Check for missing data
            missing_percentage = (df.isnull().sum().sum() / (df.shape[0] * df.shape[1])) * 100
            if missing_percentage > 50:
                issues.append(f"High missing data: {missing_percentage:.1f}% of values are missing")
            elif missing_percentage > 10:
                warnings.append(f"Moderate missing data: {missing_percentage:.1f}% of values are missing")
            
            # Check for duplicate rows
            duplicate_count = df.duplicated().sum()
            if duplicate_count > 0:
                duplicate_percentage = (duplicate_count / len(df)) * 100
                if duplicate_percentage > 10:
                    issues.append(f"High duplicate rows: {duplicate_count} ({duplicate_percentage:.1f}%)")
                else:
                    warnings.append(f"Some duplicate rows: {duplicate_count} ({duplicate_percentage:.1f}%)")
            
            # Check for columns with single values
            single_value_cols = []
            for col in df.columns:
                if df[col].nunique() <= 1:
                    single_value_cols.append(col)
            
            if single_value_cols:
                warnings.append(f"Columns with single/no values: {single_value_cols}")
            
            # Check for potential outliers in numeric columns
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            outlier_cols = []
            
            for col in numeric_cols:
                if df[col].count() > 0:
                    Q1 = df[col].quantile(0.25)
                    Q3 = df[col].quantile(0.75)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - 1.5 * IQR
                    upper_bound = Q3 + 1.5 * IQR
                    
                    outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
                    if len(outliers) > len(df) * 0.05:  # More than 5% outliers
                        outlier_cols.append(col)
            
            if outlier_cols:
                warnings.append(f"Columns with potential outliers: {outlier_cols}")
            
            return {
                'issues': issues,
                'warnings': warnings,
                'summary': {
                    'total_issues': len(issues),
                    'total_warnings': len(warnings),
                    'overall_quality': 'Good' if len(issues) == 0 else 'Poor' if len(issues) > 2 else 'Fair'
                }
            }
            
        except Exception as e:
            logger.error(f"Error detecting data quality issues: {e}")
            return {'issues': [f'Error analyzing data quality: {str(e)}']}


class DataFormatter:
    """Utility class for formatting data for display"""
    
    @staticmethod
    def format_memory_size(size_bytes: float) -> str:
        """Format memory size in human-readable format"""
        if size_bytes < 1024:
            return f"{size_bytes:.1f} B"
        elif size_bytes < 1024 * 1024:
            return f"{size_bytes/1024:.1f} KB"
        elif size_bytes < 1024 * 1024 * 1024:
            return f"{size_bytes/(1024*1024):.1f} MB"
        else:
            return f"{size_bytes/(1024*1024*1024):.1f} GB"
    
    @staticmethod
    def format_percentage(value: float, decimals: int = 1) -> str:
        """Format percentage with specified decimal places"""
        return f"{value:.{decimals}f}%"
    
    @staticmethod
    def format_number(value: float, decimals: int = 2) -> str:
        """Format number with specified decimal places"""
        if pd.isna(value):
            return "N/A"
        
        if abs(value) >= 1000000:
            return f"{value/1000000:.{decimals}f}M"
        elif abs(value) >= 1000:
            return f"{value/1000:.{decimals}f}K"
        else:
            return f"{value:.{decimals}f}"
    
    @staticmethod
    def truncate_string(text: str, max_length: int = 50) -> str:
        """Truncate string to specified length"""
        if len(text) <= max_length:
            return text
        return text[:max_length-3] + "..." 