# MTP Data Analysis Application

A professional desktop GUI application built with PyQt6 implementing advanced machine learning evaluation techniques from Chapter 5, featuring comprehensive data analysis, visualization, and clustering capabilities.

## ✨ Features

### ✅ **Phase 1: Dataset Loading** (Complete)
- Load standard datasets from scikit-learn (Iris, California Housing, Wine, Breast Cancer, Digits)
- Load datasets from seaborn (Tips, Titanic, Flights, Car Crashes)
- Upload and load CSV files with customizable parsing options
- Data preview with statistics and comprehensive quality analysis

### ✅ **Phase 2: Advanced ML Evaluation** (Complete)
- **Cross-Validation Analysis**: K-Fold and Stratified K-Fold with statistical analysis
- **Hyperparameter Tuning**: Grid Search and Random Search optimization
- **Learning Curves**: Bias-variance diagnosis and performance analysis
- **Advanced Classification Metrics**: Precision, Recall, F1-Score, ROC AUC, Confusion Matrix
- **Feature Importance Analysis**: Tree-based and permutation importance

### ✅ **Phase 3: Clustering Visualization** (Complete) 
- **K-means Clustering**: Professional algorithm implementation
- **Smart Visualization**: Automatic PCA for high-dimensional data
- **Interactive Plots**: Color-coded clusters with centroid markers
- **Educational Information**: Variance explained and quality metrics

### 🚀 **Professional Features**
- **Threaded Operations**: Non-blocking UI during computations
- **Dynamic Interface**: Context-aware parameter visibility  
- **Comprehensive Error Handling**: Professional user feedback
- **Statistical Rigor**: Confidence intervals and significance testing
- **Publication-Quality Plots**: Professional matplotlib visualizations

## Setup Instructions

### 1. Create Virtual Environment
```bash
python3 -m venv venv
```

### 2. Activate Virtual Environment
**For Fish shell users (macOS default in some cases):**
```fish
source venv/bin/activate.fish
```

**For Bash/Zsh users:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Application
```bash
python main.py
```

The desktop GUI application will open in a new window.

## Usage

### Loading Standard Datasets
1. Select "Standard Library Datasets" from the "Data Source" dropdown
2. Choose between "Scikit-learn" or "Seaborn" libraries
3. Select your desired dataset from the dropdown
4. Click "Load Dataset"

### Uploading CSV Files
1. Select "Upload CSV File" from the "Data Source" dropdown
2. Click "Browse CSV File" to select your file
3. Configure parsing options (separator, encoding, header)
4. Click "Load CSV"

### Data Preview and Analysis
Once a dataset is loaded, you'll see:
- Basic statistics (rows, columns, memory usage, missing values)
- Data types for each column
- Statistical summary and quality assessment
- Interactive data preview with adjustable row count
- Detailed column information

### Advanced Machine Learning Analysis
Navigate to the **Machine Learning** tab for advanced analysis:
1. **Select Algorithm**: Linear Regression, Decision Tree, or K-Means Clustering
2. **Choose Analysis Type**:
   - **Basic Analysis**: Standard model training and evaluation
   - **Cross-Validation**: Robust k-fold evaluation with statistics
   - **Hyperparameter Tuning**: Grid/Random search optimization
   - **Learning Curves**: Bias-variance analysis and diagnosis
   - **Advanced Metrics**: Comprehensive classification evaluation
3. **Configure Parameters**: Interface adapts based on your selections
4. **Run Analysis**: Get detailed results with educational explanations

### K-means Clustering with Visualization
For clustering analysis, you'll automatically get:
- **Statistical Results**: Silhouette score, cluster sizes, quality metrics
- **Smart Visualization**: 
  - 2D data: Uses original coordinates
  - High-dimensional data: Automatic PCA reduction with variance explanation
- **Interactive Plot**: Color-coded clusters with centroids marked
- **Educational Information**: PCA variance explanation and clustering insights

## Project Structure
```
MTP-1/
├── main.py                           # Main application entry point
├── src/                              # Source code directory
│   ├── __init__.py                   # Package initialization
│   ├── data/                         # Data loading and processing
│   │   ├── __init__.py
│   │   └── dataset_loader.py         # Dataset loading functionality
│   ├── gui/                          # GUI components
│   │   ├── __init__.py
│   │   ├── main_window.py            # Main window and controls
│   │   └── widgets.py                # Custom GUI widgets
│   └── utils/                        # Utility functions
│       ├── __init__.py
│       └── data_analyzer.py          # Data analysis utilities
├── logs/                             # Application logs (auto-created)
├── requirements.txt                  # Python dependencies
└── README.md                        # This file
```

## Available Datasets

### Scikit-learn Datasets
- **Iris**: Classic flower classification (150 samples, 4 features)
- **California Housing**: Housing price prediction (20,640 samples, 8 features)
- **Wine**: Wine classification (178 samples, 13 features)
- **Breast Cancer**: Medical diagnosis (569 samples, 30 features)
- **Digits**: Handwritten digit recognition (1797 samples, 64 features)

### Seaborn Datasets
- **Tips**: Restaurant tips data
- **Titanic**: Famous ship disaster dataset
- **Flights**: Airline passenger data
- **Car Crashes**: Traffic accident statistics

## Next Steps
- Add data visualization capabilities
- Implement machine learning algorithms
- Add model evaluation and comparison tools 