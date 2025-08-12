"""
Dataset Loading Module

This module provides functionality for loading datasets from various sources:
- Standard library datasets (scikit-learn, seaborn)
- CSV files with flexible parsing options
"""

from typing import Tuple, Optional, Union
import pandas as pd
import numpy as np
from sklearn import datasets
import seaborn as sns
from enum import Enum
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DatasetSource(Enum):
    """Enumeration for dataset sources"""
    SKLEARN = "scikit-learn"
    SEABORN = "seaborn"
    CSV = "csv"


class DatasetInfo:
    """Class to hold dataset information"""
    
    def __init__(self, name: str, description: str, source: DatasetSource, 
                 features: int = 0, samples: int = 0, task_type: str = ""):
        self.name = name
        self.description = description
        self.source = source
        self.features = features
        self.samples = samples
        self.task_type = task_type


class DatasetLoader:
    """
    Professional dataset loader with support for multiple data sources
    """
    
    # Available datasets configuration
    SKLEARN_DATASETS = {
        "Iris": {
            "loader": lambda: datasets.load_iris(),
            "description": "Classic flower classification dataset",
            "task_type": "Classification",
            "features": 4,
            "samples": 150
        },
        "California Housing": {
            "loader": lambda: datasets.fetch_california_housing(),
            "description": "California housing price prediction dataset",
            "task_type": "Regression",
            "features": 8,
            "samples": 20640
        },
        "Wine": {
            "loader": lambda: datasets.load_wine(),
            "description": "Wine classification dataset",
            "task_type": "Classification",
            "features": 13,
            "samples": 178
        },
        "Breast Cancer": {
            "loader": lambda: datasets.load_breast_cancer(),
            "description": "Medical diagnosis dataset",
            "task_type": "Classification",
            "features": 30,
            "samples": 569
        },
        "Digits": {
            "loader": lambda: datasets.load_digits(),
            "description": "Handwritten digit recognition",
            "task_type": "Classification",
            "features": 64,
            "samples": 1797
        }
    }
    
    SEABORN_DATASETS = {
        "Tips": {
            "loader": lambda: sns.load_dataset('tips'),
            "description": "Restaurant tips dataset",
            "task_type": "Analysis",
        },
        "Titanic": {
            "loader": lambda: sns.load_dataset('titanic'),
            "description": "Famous ship disaster dataset",
            "task_type": "Classification",
        },
        "Flights": {
            "loader": lambda: sns.load_dataset('flights'),
            "description": "Airline passenger data",
            "task_type": "Time Series",
        },
        "Car Crashes": {
            "loader": lambda: sns.load_dataset('car_crashes'),
            "description": "Traffic accident statistics",
            "task_type": "Analysis",
        }
    }
    
    @classmethod
    def get_available_datasets(cls, source: DatasetSource) -> list:
        """Get list of available datasets for a given source"""
        if source == DatasetSource.SKLEARN:
            return list(cls.SKLEARN_DATASETS.keys())
        elif source == DatasetSource.SEABORN:
            return list(cls.SEABORN_DATASETS.keys())
        else:
            return []
    
    @classmethod
    def get_dataset_info(cls, dataset_name: str, source: DatasetSource) -> Optional[DatasetInfo]:
        """Get information about a specific dataset"""
        try:
            if source == DatasetSource.SKLEARN and dataset_name in cls.SKLEARN_DATASETS:
                info = cls.SKLEARN_DATASETS[dataset_name]
                return DatasetInfo(
                    name=dataset_name,
                    description=info["description"],
                    source=source,
                    features=info.get("features", 0),
                    samples=info.get("samples", 0),
                    task_type=info["task_type"]
                )
            elif source == DatasetSource.SEABORN and dataset_name in cls.SEABORN_DATASETS:
                info = cls.SEABORN_DATASETS[dataset_name]
                return DatasetInfo(
                    name=dataset_name,
                    description=info["description"],
                    source=source,
                    task_type=info["task_type"]
                )
        except Exception as e:
            logger.error(f"Error getting dataset info for {dataset_name}: {e}")
        
        return None
    
    @classmethod
    def load_standard_dataset(cls, dataset_name: str, source: DatasetSource) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
        """
        Load a standard dataset from scikit-learn or seaborn
        
        Args:
            dataset_name: Name of the dataset to load
            source: Source of the dataset (SKLEARN or SEABORN)
            
        Returns:
            Tuple of (DataFrame, description) or (None, error_message)
        """
        try:
            logger.info(f"Loading {dataset_name} from {source.value}")
            
            if source == DatasetSource.SKLEARN:
                if dataset_name not in cls.SKLEARN_DATASETS:
                    return None, f"Dataset '{dataset_name}' not found in scikit-learn datasets"
                
                dataset_config = cls.SKLEARN_DATASETS[dataset_name]
                data = dataset_config["loader"]()
                
                # Create DataFrame with feature columns
                df = pd.DataFrame(data.data, columns=data.feature_names)
                df['target'] = data.target
                
                # Add target names if available
                if hasattr(data, 'target_names') and data.target_names is not None:
                    target_map = dict(enumerate(data.target_names))
                    df['target_name'] = df['target'].map(target_map)
                
                description = f"{dataset_name} Dataset ({dataset_config['task_type']})"
                logger.info(f"Successfully loaded {dataset_name}: {df.shape[0]} samples, {df.shape[1]} features")
                
                return df, description
                
            elif source == DatasetSource.SEABORN:
                if dataset_name not in cls.SEABORN_DATASETS:
                    return None, f"Dataset '{dataset_name}' not found in seaborn datasets"
                
                dataset_config = cls.SEABORN_DATASETS[dataset_name]
                df = dataset_config["loader"]()
                
                description = f"{dataset_name} Dataset (Seaborn)"
                logger.info(f"Successfully loaded {dataset_name}: {df.shape[0]} samples, {df.shape[1]} features")
                
                return df, description
            
            else:
                return None, f"Unsupported dataset source: {source}"
                
        except Exception as e:
            error_msg = f"Error loading {dataset_name}: {str(e)}"
            logger.error(error_msg)
            return None, error_msg
    
    @classmethod
    def load_csv_file(cls, file_path: str, separator: str = ",", encoding: str = "utf-8", 
                     has_header: bool = True) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
        """
        Load a CSV file with specified parsing options
        
        Args:
            file_path: Path to the CSV file
            separator: Column separator character
            encoding: File encoding
            has_header: Whether the file has a header row
            
        Returns:
            Tuple of (DataFrame, description) or (None, error_message)
        """
        try:
            logger.info(f"Loading CSV file: {file_path}")
            
            # Handle tab separator
            if separator == "\\t":
                separator = "\t"
            
            # Load the CSV file
            if has_header:
                df = pd.read_csv(file_path, sep=separator, encoding=encoding)
            else:
                df = pd.read_csv(file_path, sep=separator, encoding=encoding, header=None)
            
            # Validate the loaded data
            if df.empty:
                return None, "The CSV file is empty"
            
            file_name = file_path.split('/')[-1]
            description = f"CSV File: {file_name}"
            
            logger.info(f"Successfully loaded CSV: {df.shape[0]} samples, {df.shape[1]} features")
            
            return df, description
            
        except FileNotFoundError:
            error_msg = f"File not found: {file_path}"
            logger.error(error_msg)
            return None, error_msg
            
        except pd.errors.EmptyDataError:
            error_msg = "The CSV file is empty or has no valid data"
            logger.error(error_msg)
            return None, error_msg
            
        except pd.errors.ParserError as e:
            error_msg = f"Error parsing CSV file: {str(e)}"
            logger.error(error_msg)
            return None, error_msg
            
        except UnicodeDecodeError:
            error_msg = f"Encoding error. Try a different encoding (current: {encoding})"
            logger.error(error_msg)
            return None, error_msg
            
        except Exception as e:
            error_msg = f"Unexpected error loading CSV: {str(e)}"
            logger.error(error_msg)
            return None, error_msg


class DatasetValidator:
    """Utility class for validating loaded datasets"""
    
    @staticmethod
    def validate_dataframe(df: pd.DataFrame) -> Tuple[bool, list]:
        """
        Validate a DataFrame and return validation results
        
        Args:
            df: DataFrame to validate
            
        Returns:
            Tuple of (is_valid, list_of_issues)
        """
        issues = []
        
        if df is None:
            return False, ["DataFrame is None"]
        
        if df.empty:
            issues.append("DataFrame is empty")
        
        if df.shape[0] == 0:
            issues.append("No rows in DataFrame")
        
        if df.shape[1] == 0:
            issues.append("No columns in DataFrame")
        
        # Check for completely null columns
        null_columns = df.columns[df.isnull().all()].tolist()
        if null_columns:
            issues.append(f"Completely null columns: {null_columns}")
        
        # Check memory usage
        memory_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)
        if memory_mb > 500:  # More than 500MB
            issues.append(f"Large dataset: {memory_mb:.1f}MB - may affect performance")
        
        return len(issues) == 0, issues 