"""
Machine Learning Analysis Module

This module provides comprehensive machine learning analysis capabilities including:
- Cross-validation techniques
- Hyperparameter tuning
- Learning curves
- Advanced model evaluation metrics
"""

from typing import Dict, Any, Tuple, List, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.naive_bayes import GaussianNB, BernoulliNB, MultinomialNB
from sklearn.model_selection import (
    train_test_split, cross_val_score, StratifiedKFold, KFold,
    GridSearchCV, RandomizedSearchCV, learning_curve, validation_curve
)
from sklearn.metrics import (
    mean_squared_error, accuracy_score, silhouette_score,
    classification_report, confusion_matrix, roc_auc_score,
    precision_recall_fscore_support, mean_absolute_error, r2_score
)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')


class MLAnalyzer:
    """Class for performing machine learning analysis on datasets"""
    
    @staticmethod
    def prepare_data(df: pd.DataFrame, target_column: str, features: List[str] = None) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Prepare data for ML analysis by handling missing values and encoding categorical variables.
        
        Args:
            df: Input DataFrame
            target_column: Name of the target column
            features: List of feature columns to use. If None, uses all numeric columns except target
            
        Returns:
            Tuple of (X, y) where X is feature DataFrame and y is target Series
        """
        # Create copy to avoid modifying original data
        df_copy = df.copy()
        
        # If features not specified, use all numeric columns except target
        if features is None:
            numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
            features = [col for col in numeric_cols if col != target_column]
        
        # Handle missing values
        for col in features + [target_column]:
            if df_copy[col].dtype in ['int64', 'float64']:
                df_copy[col].fillna(df_copy[col].mean(), inplace=True)
            else:
                df_copy[col].fillna(df_copy[col].mode()[0], inplace=True)
        
        # Encode categorical variables
        encoders = {}
        for col in features + [target_column]:
            if df_copy[col].dtype == 'object':
                encoders[col] = LabelEncoder()
                df_copy[col] = encoders[col].fit_transform(df_copy[col])
        
        X = df_copy[features]
        y = df_copy[target_column]
        
        return X, y
    
    @staticmethod
    def linear_regression_analysis(df: pd.DataFrame, target_column: str, 
                                 features: List[str] = None, test_size: float = 0.2
                                ) -> Dict[str, Any]:
        """
        Perform linear regression analysis.
        
        Returns dictionary containing:
        - Model coefficients
        - R-squared score
        - Mean squared error
        - Feature importance
        """
        try:
            # Prepare data
            X, y = MLAnalyzer.prepare_data(df, target_column, features)
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )
            
            # Train model
            model = LinearRegression()
            model.fit(X_train, y_train)
            
            # Make predictions
            y_pred = model.predict(X_test)
            
            # Calculate metrics
            results = {
                'algorithm': 'Linear Regression',
                'r2_score': model.score(X_test, y_test),
                'mse': mean_squared_error(y_test, y_pred),
                'coefficients': dict(zip(X.columns, model.coef_)),
                'intercept': model.intercept_,
                'feature_importance': dict(zip(X.columns, np.abs(model.coef_))),
                'test_size': test_size,
                'n_samples': len(df)
            }
            
            return results
            
        except Exception as e:
            return {'error': str(e)}
    
    @staticmethod
    def decision_tree_analysis(df: pd.DataFrame, target_column: str,
                             features: List[str] = None, test_size: float = 0.2,
                             max_depth: int = 5) -> Dict[str, Any]:
        """
        Perform decision tree classification analysis.
        
        Returns dictionary containing:
        - Accuracy score
        - Feature importance
        - Model parameters
        """
        try:
            # Prepare data
            X, y = MLAnalyzer.prepare_data(df, target_column, features)
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )
            
            # Train model
            model = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
            model.fit(X_train, y_train)
            
            # Make predictions
            y_pred = model.predict(X_test)
            
            # Calculate metrics
            results = {
                'algorithm': 'Decision Tree',
                'accuracy': accuracy_score(y_test, y_pred),
                'feature_importance': dict(zip(X.columns, model.feature_importances_)),
                'max_depth': max_depth,
                'test_size': test_size,
                'n_samples': len(df),
                'n_classes': len(np.unique(y))
            }
            
            return results
            
        except Exception as e:
            return {'error': str(e)}

    @staticmethod
    def naive_bayes_analysis(df: pd.DataFrame, target_column: str,
                             features: List[str] = None, test_size: float = 0.2,
                             variant: str = "gaussian", alpha: float = 1.0
                            ) -> Dict[str, Any]:
        """
        Perform Naive Bayes classification analysis.
        
        Variants:
        - gaussian: continuous features
        - bernoulli: binary features (binarize > 0)
        - multinomial: non-negative count features
        """
        try:
            # Prepare data
            X, y = MLAnalyzer.prepare_data(df, target_column, features)
            
            # Choose model variant
            variant_key = variant.lower()
            if variant_key == "bernoulli":
                model = BernoulliNB(alpha=alpha, binarize=0.0)
            elif variant_key == "multinomial":
                if (X < 0).any().any():
                    return {'error': 'MultinomialNB requires non-negative feature values'}
                model = MultinomialNB(alpha=alpha)
            else:
                model = GaussianNB()
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42, stratify=y
            )
            
            # Train model
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            results = {
                'algorithm': f"Naive Bayes ({variant.title()})",
                'variant': variant_key,
                'alpha': float(alpha),
                'accuracy': float(accuracy_score(y_test, y_pred)),
                'test_size': test_size,
                'n_samples': len(df),
                'n_classes': len(np.unique(y))
            }
            
            return results
            
        except Exception as e:
            return {'error': str(e)}
    
    @staticmethod
    def kmeans_analysis(df: pd.DataFrame, features: List[str] = None,
                       n_clusters: int = 3) -> Dict[str, Any]:
        """
        Perform K-means clustering analysis with visualization data.
        
        Returns dictionary containing:
        - Cluster assignments
        - Cluster centers  
        - Silhouette score
        - Visualization data (2D coordinates for plotting)
        """
        try:
            # Prepare data (no target column for clustering)
            if features is None:
                numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
                features = list(numeric_cols)
            
            X = df[features].copy()
            
            # Handle missing values
            for col in features:
                X[col].fillna(X[col].mean(), inplace=True)
            
            # Standardize features for better clustering and visualization
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            
            # Train model on scaled data
            model = KMeans(n_clusters=n_clusters, random_state=42)
            cluster_labels = model.fit_predict(X_scaled)
            
            # Prepare visualization data
            viz_data = MLAnalyzer._prepare_cluster_visualization(
                X_scaled, cluster_labels, model.cluster_centers_, features
            )
            
            # Calculate metrics
            results = {
                'algorithm': 'K-Means Clustering',
                'n_clusters': n_clusters,
                'silhouette_score': silhouette_score(X_scaled, cluster_labels),
                'cluster_centers': dict(zip(
                    [f'Cluster {i}' for i in range(n_clusters)],
                    model.cluster_centers_.tolist()
                )),
                'cluster_sizes': dict(zip(
                    [f'Cluster {i}' for i in range(n_clusters)],
                    np.bincount(cluster_labels).tolist()
                )),
                'cluster_assignments': cluster_labels.tolist(),
                'features_used': features,
                'n_samples': len(df),
                'visualization': viz_data
            }
            
            return results
            
        except Exception as e:
            return {'error': str(e)}

    @staticmethod
    def agglomerative_analysis(df: pd.DataFrame, features: List[str] = None,
                              n_clusters: int = 3, linkage: str = "ward",
                              metric: str = "euclidean") -> Dict[str, Any]:
        """
        Perform Agglomerative Clustering analysis with visualization data.
        
        Returns dictionary containing:
        - Cluster assignments
        - Cluster sizes
        - Silhouette score (if applicable)
        - Visualization data (2D coordinates for plotting)
        """
        try:
            # Prepare data (no target column for clustering)
            if features is None:
                numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
                features = list(numeric_cols)
            
            if not features:
                return {'error': 'No numeric features available for clustering'}
            
            X = df[features].copy()
            
            # Handle missing values
            for col in features:
                if X[col].dtype in ['int64', 'float64']:
                    X[col].fillna(X[col].mean(), inplace=True)
                else:
                    return {'error': f'Non-numeric feature not supported for clustering: {col}'}
            
            # Standardize features for better clustering and visualization
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            
            # Ward linkage requires Euclidean metric
            if linkage == "ward":
                metric = "euclidean"
            
            # Train model
            model = AgglomerativeClustering(
                n_clusters=n_clusters,
                linkage=linkage,
                metric=metric
            )
            cluster_labels = model.fit_predict(X_scaled)
            
            # Compute cluster centers for visualization (mean of points in each cluster)
            cluster_centers = []
            for i in range(n_clusters):
                cluster_mask = cluster_labels == i
                if np.any(cluster_mask):
                    cluster_centers.append(X_scaled[cluster_mask].mean(axis=0))
                else:
                    cluster_centers.append(np.zeros(X_scaled.shape[1]))
            cluster_centers = np.array(cluster_centers)
            
            # Prepare visualization data
            viz_data = MLAnalyzer._prepare_cluster_visualization(
                X_scaled, cluster_labels, cluster_centers, features
            )
            
            # Calculate silhouette score if valid
            unique_labels = np.unique(cluster_labels)
            if 1 < len(unique_labels) < len(df):
                silhouette = silhouette_score(X_scaled, cluster_labels)
            else:
                silhouette = None
            
            # Calculate cluster sizes
            cluster_sizes = dict(zip(
                [f'Cluster {i}' for i in range(n_clusters)],
                np.bincount(cluster_labels, minlength=n_clusters).tolist()
            ))
            
            results = {
                'algorithm': 'Agglomerative Clustering',
                'n_clusters': n_clusters,
                'linkage': linkage,
                'metric': metric,
                'silhouette_score': None if silhouette is None else float(silhouette),
                'cluster_sizes': cluster_sizes,
                'cluster_assignments': cluster_labels.tolist(),
                'features_used': features,
                'n_samples': len(df),
                'visualization': viz_data
            }
            
            return results
            
        except Exception as e:
            return {'error': str(e)}

    @staticmethod
    def dbscan_analysis(df: pd.DataFrame, features: List[str] = None,
                       eps: float = 0.5, min_samples: int = 5,
                       metric: str = "euclidean") -> Dict[str, Any]:
        """
        Perform DBSCAN clustering analysis with visualization data.
        
        Returns dictionary containing:
        - Cluster assignments
        - Cluster sizes
        - Noise/core/boundary counts
        - Silhouette score (if applicable)
        - Visualization data (2D coordinates for plotting)
        """
        try:
            # Prepare data (no target column for clustering)
            if features is None:
                numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
                features = list(numeric_cols)
            
            if not features:
                return {'error': 'No numeric features available for clustering'}
            
            X = df[features].copy()
            
            # Handle missing values
            for col in features:
                if X[col].dtype in ['int64', 'float64']:
                    X[col].fillna(X[col].mean(), inplace=True)
                else:
                    return {'error': f'Non-numeric feature not supported for clustering: {col}'}
            
            # Standardize features for better clustering and visualization
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            
            # Train model
            model = DBSCAN(
                eps=eps,
                min_samples=min_samples,
                metric=metric
            )
            cluster_labels = model.fit_predict(X_scaled)
            
            # Core, boundary, noise masks
            core_indices = getattr(model, 'core_sample_indices_', [])
            core_mask = np.zeros(len(df), dtype=bool)
            core_mask[core_indices] = True
            noise_mask = cluster_labels == -1
            boundary_mask = (~core_mask) & (~noise_mask)
            
            # Cluster sizes (exclude noise)
            unique_labels = sorted([lbl for lbl in np.unique(cluster_labels) if lbl != -1])
            cluster_sizes = {
                f'Cluster {lbl}': int(np.sum(cluster_labels == lbl))
                for lbl in unique_labels
            }
            
            # Compute cluster centers for visualization (mean of points in each cluster)
            n_features = X_scaled.shape[1]
            if unique_labels:
                cluster_centers = np.array([
                    X_scaled[cluster_labels == lbl].mean(axis=0)
                    for lbl in unique_labels
                ])
            else:
                cluster_centers = np.empty((0, n_features))
            
            # Prepare visualization data
            viz_data = MLAnalyzer._prepare_cluster_visualization(
                X_scaled, cluster_labels, cluster_centers, features
            )
            
            # Calculate silhouette score (only on non-noise points)
            silhouette = None
            if len(unique_labels) >= 2:
                non_noise_mask = ~noise_mask
                if np.sum(non_noise_mask) > len(unique_labels):
                    silhouette = silhouette_score(
                        X_scaled[non_noise_mask],
                        cluster_labels[non_noise_mask]
                    )
            
            results = {
                'algorithm': 'DBSCAN',
                'eps': float(eps),
                'min_samples': int(min_samples),
                'metric': metric,
                'n_clusters': len(unique_labels),
                'silhouette_score': None if silhouette is None else float(silhouette),
                'cluster_sizes': cluster_sizes,
                'cluster_assignments': cluster_labels.tolist(),
                'noise_count': int(np.sum(noise_mask)),
                'core_count': int(np.sum(core_mask)),
                'boundary_count': int(np.sum(boundary_mask)),
                'core_samples': core_mask.tolist(),
                'boundary_samples': boundary_mask.tolist(),
                'noise_samples': noise_mask.tolist(),
                'features_used': features,
                'n_samples': len(df),
                'visualization': viz_data
            }
            
            return results
            
        except Exception as e:
            return {'error': str(e)}
    
    @staticmethod
    def _prepare_cluster_visualization(X_scaled, cluster_labels, cluster_centers, features):
        """
        Prepare visualization data for K-means clusters.
        
        For 2D data: use original coordinates
        For higher dimensions: use PCA to reduce to 2D
        """
        try:
            n_features = X_scaled.shape[1]
            
            if n_features == 2:
                # Use original 2D coordinates
                viz_coords = X_scaled
                viz_centers = cluster_centers
                explained_variance = [100.0, 0.0]  # 100% variance preserved
                component_names = features[:2]
                pca_used = False
                
            else:
                # Use PCA to reduce to 2D for visualization
                pca = PCA(n_components=2, random_state=42)
                viz_coords = pca.fit_transform(X_scaled)
                viz_centers = pca.transform(cluster_centers)
                explained_variance = (pca.explained_variance_ratio_ * 100).tolist()
                component_names = [f'PC1 ({explained_variance[0]:.1f}%)', 
                                 f'PC2 ({explained_variance[1]:.1f}%)']
                pca_used = True
            
            return {
                'coordinates': viz_coords.tolist(),
                'cluster_centers': viz_centers.tolist(),
                'cluster_labels': cluster_labels.tolist(),
                'pca_used': pca_used,
                'explained_variance': explained_variance,
                'component_names': component_names,
                'total_variance_explained': sum(explained_variance) if pca_used else 100.0
            }
            
        except Exception as e:
            return {
                'coordinates': [],
                'cluster_centers': [],
                'cluster_labels': [],
                'pca_used': False,
                'explained_variance': [0, 0],
                'component_names': ['X', 'Y'],
                'error': str(e)
            }
    
    @staticmethod
    def cross_validation_analysis(df: pd.DataFrame, target_column: str,
                                algorithm: str = 'linear_regression',
                                features: List[str] = None, cv_folds: int = 5,
                                **kwargs) -> Dict[str, Any]:
        """
        Perform cross-validation analysis with detailed statistics.
        
        Args:
            df: Input DataFrame
            target_column: Name of target column
            algorithm: Algorithm to use ('linear_regression', 'decision_tree')
            features: List of feature columns
            cv_folds: Number of cross-validation folds
            **kwargs: Additional parameters for the algorithm
            
        Returns:
            Dictionary containing CV results and statistics
        """
        try:
            # Prepare data
            X, y = MLAnalyzer.prepare_data(df, target_column, features)
            
            # Choose algorithm and scorer
            if algorithm == 'linear_regression':
                model = LinearRegression()
                scorer = 'r2'
                is_classification = False
            elif algorithm == 'decision_tree':
                max_depth = kwargs.get('max_depth', 5)
                model = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
                scorer = 'accuracy'
                is_classification = True
            elif algorithm == 'naive_bayes':
                variant = kwargs.get('variant') or 'gaussian'
                variant = str(variant).lower()
                alpha = kwargs.get('alpha', 1.0)
                if variant == 'bernoulli':
                    model = BernoulliNB(alpha=alpha, binarize=0.0)
                elif variant == 'multinomial':
                    if (X < 0).any().any():
                        return {'error': 'MultinomialNB requires non-negative feature values'}
                    model = MultinomialNB(alpha=alpha)
                else:
                    model = GaussianNB()
                scorer = 'accuracy'
                is_classification = True
            else:
                return {'error': f'Unsupported algorithm: {algorithm}'}
            
            # Choose appropriate CV strategy
            if is_classification:
                try:
                    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
                except ValueError:
                    # Fall back to regular KFold if stratification fails
                    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
            else:
                cv = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
            
            # Perform cross-validation
            cv_scores = cross_val_score(model, X, y, cv=cv, scoring=scorer)
            
            # Calculate additional metrics for each fold
            fold_results = []
            for i, (train_idx, test_idx) in enumerate(cv.split(X, y)):
                X_train_fold, X_test_fold = X.iloc[train_idx], X.iloc[test_idx]
                y_train_fold, y_test_fold = y.iloc[train_idx], y.iloc[test_idx]
                
                # Train model
                model.fit(X_train_fold, y_train_fold)
                y_pred_fold = model.predict(X_test_fold)
                
                if is_classification:
                    fold_metrics = {
                        'fold': i + 1,
                        'accuracy': accuracy_score(y_test_fold, y_pred_fold),
                        'samples': len(y_test_fold)
                    }
                else:
                    fold_metrics = {
                        'fold': i + 1,
                        'r2_score': r2_score(y_test_fold, y_pred_fold),
                        'mse': mean_squared_error(y_test_fold, y_pred_fold),
                        'mae': mean_absolute_error(y_test_fold, y_pred_fold),
                        'samples': len(y_test_fold)
                    }
                
                fold_results.append(fold_metrics)
            
            # Calculate summary statistics
            results = {
                'algorithm': algorithm,
                'cv_method': 'Stratified K-Fold' if is_classification else 'K-Fold',
                'n_folds': cv_folds,
                'cv_scores': cv_scores.tolist(),
                'mean_score': float(np.mean(cv_scores)),
                'std_score': float(np.std(cv_scores)),
                'min_score': float(np.min(cv_scores)),
                'max_score': float(np.max(cv_scores)),
                'confidence_interval_95': [
                    float(np.mean(cv_scores) - 1.96 * np.std(cv_scores) / np.sqrt(cv_folds)),
                    float(np.mean(cv_scores) + 1.96 * np.std(cv_scores) / np.sqrt(cv_folds))
                ],
                'fold_details': fold_results,
                'scorer': scorer,
                'n_samples': len(df),
                'n_features': len(X.columns)
            }
            
            return results
            
        except Exception as e:
            return {'error': str(e)}
    
    @staticmethod
    def hyperparameter_tuning(df: pd.DataFrame, target_column: str,
                             algorithm: str = 'decision_tree',
                             features: List[str] = None,
                             search_method: str = 'grid',
                             cv_folds: int = 3,
                             n_iter: int = 10) -> Dict[str, Any]:
        """
        Perform hyperparameter tuning using Grid Search or Random Search.
        
        Args:
            df: Input DataFrame
            target_column: Name of target column
            algorithm: Algorithm to tune
            features: List of feature columns
            search_method: 'grid' or 'random'
            cv_folds: Number of CV folds for tuning
            n_iter: Number of iterations for random search
            
        Returns:
            Dictionary containing best parameters and scores
        """
        try:
            # Prepare data
            X, y = MLAnalyzer.prepare_data(df, target_column, features)
            
            # Define parameter grids
            if algorithm == 'decision_tree':
                model = DecisionTreeClassifier(random_state=42)
                param_grid = {
                    'max_depth': [3, 5, 7, 10, None],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4],
                    'criterion': ['gini', 'entropy']
                }
                scorer = 'accuracy'
                cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
            elif algorithm == 'linear_regression':
                from sklearn.linear_model import Ridge
                model = Ridge(random_state=42)
                param_grid = {
                    'alpha': [0.01, 0.1, 1.0, 10.0, 100.0],
                    'fit_intercept': [True, False],
                    'solver': ['auto', 'svd', 'cholesky']
                }
                scorer = 'r2'
                cv = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
            else:
                return {'error': f'Hyperparameter tuning not supported for {algorithm}'}
            
            # Perform search
            if search_method == 'grid':
                search = GridSearchCV(
                    model, param_grid, cv=cv, scoring=scorer,
                    n_jobs=-1, verbose=0
                )
            else:  # random search
                search = RandomizedSearchCV(
                    model, param_grid, cv=cv, scoring=scorer,
                    n_iter=n_iter, n_jobs=-1, verbose=0, random_state=42
                )
            
            search.fit(X, y)
            
            # Get results
            results = {
                'algorithm': algorithm,
                'search_method': search_method,
                'best_score': float(search.best_score_),
                'best_params': search.best_params_,
                'cv_folds': cv_folds,
                'scorer': scorer,
                'n_candidates': len(search.cv_results_['params'])
            }
            
            # Add top 5 parameter combinations
            cv_results = pd.DataFrame(search.cv_results_)
            top_results = cv_results.nlargest(5, 'mean_test_score')[
                ['params', 'mean_test_score', 'std_test_score']
            ]
            
            results['top_5_params'] = []
            for _, row in top_results.iterrows():
                results['top_5_params'].append({
                    'params': row['params'],
                    'mean_score': float(row['mean_test_score']),
                    'std_score': float(row['std_test_score'])
                })
            
            return results
            
        except Exception as e:
            return {'error': str(e)}
    
    @staticmethod
    def learning_curves_analysis(df: pd.DataFrame, target_column: str,
                               algorithm: str = 'decision_tree',
                               features: List[str] = None,
                               cv_folds: int = 3) -> Dict[str, Any]:
        """
        Generate learning curves to analyze model performance vs training set size.
        
        Args:
            df: Input DataFrame
            target_column: Name of target column
            algorithm: Algorithm to analyze
            features: List of feature columns
            cv_folds: Number of CV folds
            
        Returns:
            Dictionary containing learning curve data
        """
        try:
            # Prepare data
            X, y = MLAnalyzer.prepare_data(df, target_column, features)
            
            # Choose model and scorer
            if algorithm == 'linear_regression':
                model = LinearRegression()
                scorer = 'r2'
                cv = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
            elif algorithm == 'decision_tree':
                model = DecisionTreeClassifier(max_depth=5, random_state=42)
                scorer = 'accuracy'
                cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
            else:
                return {'error': f'Learning curves not supported for {algorithm}'}
            
            # Define training sizes
            train_sizes = np.linspace(0.1, 1.0, 10)
            
            # Generate learning curves
            train_sizes_abs, train_scores, val_scores = learning_curve(
                model, X, y, train_sizes=train_sizes, cv=cv,
                scoring=scorer, n_jobs=-1, random_state=42
            )
            
            # Calculate statistics
            train_mean = np.mean(train_scores, axis=1)
            train_std = np.std(train_scores, axis=1)
            val_mean = np.mean(val_scores, axis=1)
            val_std = np.std(val_scores, axis=1)
            
            results = {
                'algorithm': algorithm,
                'scorer': scorer,
                'train_sizes': train_sizes_abs.tolist(),
                'train_scores_mean': train_mean.tolist(),
                'train_scores_std': train_std.tolist(),
                'val_scores_mean': val_mean.tolist(),
                'val_scores_std': val_std.tolist(),
                'final_train_score': float(train_mean[-1]),
                'final_val_score': float(val_mean[-1]),
                'performance_gap': float(train_mean[-1] - val_mean[-1]),
                'cv_folds': cv_folds
            }
            
            # Diagnose bias/variance
            gap = train_mean[-1] - val_mean[-1]
            if val_mean[-1] < 0.7:  # Poor performance overall
                if gap < 0.05:
                    diagnosis = "High Bias (Underfitting)"
                else:
                    diagnosis = "High Bias and Variance"
            elif gap > 0.1:
                diagnosis = "High Variance (Overfitting)"
            else:
                diagnosis = "Good Fit"
            
            results['diagnosis'] = diagnosis
            
            return results
            
        except Exception as e:
            return {'error': str(e)}
    
    @staticmethod
    def advanced_classification_metrics(df: pd.DataFrame, target_column: str,
                                      features: List[str] = None,
                                      test_size: float = 0.2) -> Dict[str, Any]:
        """
        Calculate comprehensive classification metrics.
        
        Returns:
            Dictionary with precision, recall, F1, confusion matrix, etc.
        """
        try:
            # Prepare data
            X, y = MLAnalyzer.prepare_data(df, target_column, features)
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42, stratify=y
            )
            
            # Train model
            model = DecisionTreeClassifier(max_depth=5, random_state=42)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            # Calculate metrics
            precision, recall, f1, support = precision_recall_fscore_support(
                y_test, y_pred, average=None
            )
            
            # Confusion matrix
            cm = confusion_matrix(y_test, y_pred)
            
            results = {
                'algorithm': 'Decision Tree Classification',
                'accuracy': float(accuracy_score(y_test, y_pred)),
                'macro_avg_precision': float(np.mean(precision)),
                'macro_avg_recall': float(np.mean(recall)),
                'macro_avg_f1': float(np.mean(f1)),
                'weighted_avg_precision': float(np.average(precision, weights=support)),
                'weighted_avg_recall': float(np.average(recall, weights=support)),
                'weighted_avg_f1': float(np.average(f1, weights=support)),
                'confusion_matrix': cm.tolist(),
                'class_metrics': [],
                'n_classes': len(np.unique(y)),
                'test_size': test_size
            }
            
            # Per-class metrics
            unique_classes = np.unique(y)
            for i, class_label in enumerate(unique_classes):
                results['class_metrics'].append({
                    'class': int(class_label) if np.issubdtype(type(class_label), np.integer) else str(class_label),
                    'precision': float(precision[i]),
                    'recall': float(recall[i]),
                    'f1_score': float(f1[i]),
                    'support': int(support[i])
                })
            
            # ROC AUC for binary classification
            if len(unique_classes) == 2:
                try:
                    y_pred_proba = model.predict_proba(X_test)[:, 1]
                    results['roc_auc'] = float(roc_auc_score(y_test, y_pred_proba))
                except:
                    results['roc_auc'] = 'N/A'
            
            return results
            
        except Exception as e:
            return {'error': str(e)}
