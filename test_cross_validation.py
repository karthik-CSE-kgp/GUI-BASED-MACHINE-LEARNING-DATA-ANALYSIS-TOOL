#!/usr/bin/env python3
"""
Test script for cross-validation functionality
"""

import sys
from pathlib import Path
import pandas as pd
from sklearn import datasets

# Add src directory to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.utils.ml_analyzer import MLAnalyzer

def test_cross_validation():
    """Test cross-validation with different datasets and algorithms"""
    
    print("🧪 Testing Cross-Validation Functionality")
    print("=" * 50)
    
    # Test 1: Classification with Iris dataset
    print("\n1. Testing Classification (Iris dataset)")
    print("-" * 40)
    
    try:
        # Load Iris dataset
        iris = datasets.load_iris()
        df_iris = pd.DataFrame(iris.data, columns=iris.feature_names)
        df_iris['target'] = iris.target
        
        print(f"✅ Loaded Iris dataset: {df_iris.shape}")
        print(f"   Features: {list(df_iris.columns[:-1])}")
        print(f"   Target classes: {sorted(df_iris['target'].unique())}")
        
        # Test cross-validation
        results = MLAnalyzer.cross_validation_analysis(
            df_iris, 
            target_column='target',
            algorithm='decision_tree',
            cv_folds=5
        )
        
        if 'error' in results:
            print(f"❌ Error: {results['error']}")
            return False
        else:
            print(f"✅ Cross-validation completed successfully!")
            print(f"   CV Method: {results['cv_method']}")
            print(f"   Mean Score: {results['mean_score']:.4f}")
            print(f"   Std Score: {results['std_score']:.4f}")
            print(f"   Confidence Interval: [{results['confidence_interval_95'][0]:.4f}, {results['confidence_interval_95'][1]:.4f}]")
            print(f"   Number of folds: {len(results['fold_details'])}")
            
            # Show first few fold results
            for i, fold in enumerate(results['fold_details'][:3]):
                print(f"   Fold {fold['fold']}: Accuracy = {fold['accuracy']:.4f}")
            
    except Exception as e:
        print(f"❌ Error in classification test: {str(e)}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test 2: Regression with California Housing
    print("\n2. Testing Regression (California Housing dataset)")
    print("-" * 40)
    
    try:
        # Load California Housing dataset
        housing = datasets.fetch_california_housing()
        df_housing = pd.DataFrame(housing.data, columns=housing.feature_names)
        df_housing['target'] = housing.target
        
        # Use smaller subset for faster testing
        df_housing_small = df_housing.sample(n=1000, random_state=42)
        
        print(f"✅ Loaded Housing dataset: {df_housing_small.shape}")
        print(f"   Features: {list(df_housing_small.columns[:-1])}")
        print(f"   Target range: [{df_housing_small['target'].min():.2f}, {df_housing_small['target'].max():.2f}]")
        
        # Test cross-validation
        results = MLAnalyzer.cross_validation_analysis(
            df_housing_small,
            target_column='target', 
            algorithm='linear_regression',
            cv_folds=3  # Use fewer folds for faster testing
        )
        
        if 'error' in results:
            print(f"❌ Error: {results['error']}")
            return False
        else:
            print(f"✅ Cross-validation completed successfully!")
            print(f"   CV Method: {results['cv_method']}")
            print(f"   Mean R² Score: {results['mean_score']:.4f}")
            print(f"   Std Score: {results['std_score']:.4f}")
            print(f"   Confidence Interval: [{results['confidence_interval_95'][0]:.4f}, {results['confidence_interval_95'][1]:.4f}]")
            
            # Show first few fold results  
            for i, fold in enumerate(results['fold_details'][:3]):
                print(f"   Fold {fold['fold']}: R² = {fold['r2_score']:.4f}, MSE = {fold['mse']:.4f}")
                
    except Exception as e:
        print(f"❌ Error in regression test: {str(e)}")
        import traceback
        traceback.print_exc()
        return False
    
    print(f"\n🎉 All cross-validation tests passed successfully!")
    return True

def test_hyperparameter_tuning():
    """Test hyperparameter tuning functionality"""
    
    print("\n\n🔧 Testing Hyperparameter Tuning")
    print("=" * 50)
    
    try:
        # Load Iris for quick testing
        iris = datasets.load_iris()
        df_iris = pd.DataFrame(iris.data, columns=iris.feature_names)
        df_iris['target'] = iris.target
        
        print("Testing hyperparameter tuning with Decision Tree...")
        
        results = MLAnalyzer.hyperparameter_tuning(
            df_iris,
            target_column='target',
            algorithm='decision_tree',
            search_method='grid',
            cv_folds=3,  # Fewer folds for speed
            n_iter=5
        )
        
        if 'error' in results:
            print(f"❌ Error: {results['error']}")
            return False
        else:
            print(f"✅ Hyperparameter tuning completed!")
            print(f"   Search Method: {results['search_method']}")
            print(f"   Best Score: {results['best_score']:.4f}")
            print(f"   Best Parameters: {results['best_params']}")
            print(f"   Candidates Evaluated: {results['n_candidates']}")
            
            return True
            
    except Exception as e:
        print(f"❌ Error in hyperparameter tuning test: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def test_learning_curves():
    """Test learning curves functionality"""
    
    print("\n\n📈 Testing Learning Curves")
    print("=" * 50)
    
    try:
        # Load Iris for testing
        iris = datasets.load_iris()
        df_iris = pd.DataFrame(iris.data, columns=iris.feature_names)
        df_iris['target'] = iris.target
        
        print("Testing learning curves with Decision Tree...")
        
        results = MLAnalyzer.learning_curves_analysis(
            df_iris,
            target_column='target',
            algorithm='decision_tree',
            cv_folds=3
        )
        
        if 'error' in results:
            print(f"❌ Error: {results['error']}")
            return False
        else:
            print(f"✅ Learning curves completed!")
            print(f"   Final Training Score: {results['final_train_score']:.4f}")
            print(f"   Final Validation Score: {results['final_val_score']:.4f}")
            print(f"   Performance Gap: {results['performance_gap']:.4f}")
            print(f"   Diagnosis: {results['diagnosis']}")
            
            return True
            
    except Exception as e:
        print(f"❌ Error in learning curves test: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("🚀 Starting ML Analyzer Tests")
    print("=" * 60)
    
    success = True
    
    # Test cross-validation
    if not test_cross_validation():
        success = False
    
    # Test hyperparameter tuning
    if not test_hyperparameter_tuning():
        success = False
        
    # Test learning curves
    if not test_learning_curves():
        success = False
    
    print("\n" + "=" * 60)
    if success:
        print("🎉 All tests PASSED! Your ML analyzer is working correctly.")
    else:
        print("❌ Some tests FAILED. Check the error messages above.")
        sys.exit(1)
