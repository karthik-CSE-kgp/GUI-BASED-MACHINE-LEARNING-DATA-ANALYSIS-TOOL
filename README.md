# MTP Data Analysis Application

A desktop GUI application built with PyQt6 for loading datasets, data visualization, and machine learning analysis.

## Features

### Phase 1 (Current)
- ✅ **Dataset Loading**
  - Load standard datasets from scikit-learn (Iris, Boston Housing, Wine, Breast Cancer, Digits)
  - Load datasets from seaborn (Tips, Titanic, Flights, Car Crashes)
  - Upload and load CSV files with customizable parsing options
  - Data preview with statistics and information

### Upcoming Phases
- 📊 **Data Visualization** (Phase 2)
- 🤖 **Machine Learning Algorithms** (Phase 3)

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

### Data Preview
Once a dataset is loaded, you'll see:
- Basic statistics (rows, columns, memory usage, missing values)
- Data types for each column
- Statistical summary
- Interactive data preview with adjustable row count
- Detailed column information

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