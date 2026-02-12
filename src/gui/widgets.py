"""
Custom GUI Widgets

This module contains custom PyQt6 widgets for the data analysis application.
"""

from typing import Optional, Dict, Any, List, Tuple
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import pandas as pd
import numpy as np
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, 
                            QTableWidget, QTableWidgetItem, QGroupBox, 
                            QGridLayout, QTabWidget, QSpinBox, QDoubleSpinBox,
                            QTextEdit, QScrollArea, QFrame, QProgressBar,
                            QSplitter, QComboBox, QPushButton)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFont, QPalette, QColor

from ..utils.data_analyzer import DataAnalyzer, DataFormatter
from ..utils.ml_analyzer import MLAnalyzer


class DatasetOverviewWidget(QWidget):
    """Widget to display dataset overview metrics"""
    
    def __init__(self):
        super().__init__()
        self.init_ui()
        
    def init_ui(self):
        """Initialize the user interface"""
        layout = QVBoxLayout()
        
        # Title
        title = QLabel("Dataset Overview")
        title.setFont(QFont("Arial", 12, QFont.Weight.Bold))
        layout.addWidget(title)
        
        # Metrics grid
        self.metrics_group = QGroupBox()
        metrics_layout = QGridLayout()
        
        # Create metric labels
        self.rows_label = QLabel("Rows: -")
        self.cols_label = QLabel("Columns: -")
        self.memory_label = QLabel("Memory: -")
        self.missing_label = QLabel("Missing: -")
        self.duplicates_label = QLabel("Duplicates: -")
        self.quality_label = QLabel("Quality: -")
        
        # Style the labels
        font = QFont("Arial", 10)
        for label in [self.rows_label, self.cols_label, self.memory_label, 
                     self.missing_label, self.duplicates_label, self.quality_label]:
            label.setFont(font)
            label.setStyleSheet("padding: 5px; border: 1px solid #ddd; border-radius: 3px;")
        
        # Arrange in grid
        metrics_layout.addWidget(self.rows_label, 0, 0)
        metrics_layout.addWidget(self.cols_label, 0, 1)
        metrics_layout.addWidget(self.memory_label, 1, 0)
        metrics_layout.addWidget(self.missing_label, 1, 1)
        metrics_layout.addWidget(self.duplicates_label, 2, 0)
        metrics_layout.addWidget(self.quality_label, 2, 1)
        
        self.metrics_group.setLayout(metrics_layout)
        layout.addWidget(self.metrics_group)
        
        self.setLayout(layout)
    
    def update_overview(self, df: pd.DataFrame):
        """Update the overview with new data"""
        if df is None or df.empty:
            self.clear_overview()
            return
        
        try:
            # Get analysis results
            basic_info = DataAnalyzer.get_basic_info(df)
            quality_info = DataAnalyzer.detect_data_quality_issues(df)
            
            # Update labels
            self.rows_label.setText(f"Rows: {basic_info.get('rows', 0):,}")
            self.cols_label.setText(f"Columns: {basic_info.get('columns', 0)}")
            
            memory_kb = basic_info.get('memory_usage_kb', 0)
            self.memory_label.setText(f"Memory: {DataFormatter.format_memory_size(memory_kb * 1024)}")
            
            missing_count = basic_info.get('missing_values', 0)
            missing_pct = basic_info.get('missing_percentage', 0)
            self.missing_label.setText(f"Missing: {missing_count:,} ({missing_pct:.1f}%)")
            
            duplicate_count = basic_info.get('duplicate_rows', 0)
            self.duplicates_label.setText(f"Duplicates: {duplicate_count:,}")
            
            quality = quality_info.get('summary', {}).get('overall_quality', 'Unknown')
            self.quality_label.setText(f"Quality: {quality}")
            
            # Color-code quality
            if quality == 'Good':
                self.quality_label.setStyleSheet("padding: 5px; border: 1px solid #4CAF50; border-radius: 3px; background-color: #E8F5E8;")
            elif quality == 'Fair':
                self.quality_label.setStyleSheet("padding: 5px; border: 1px solid #FF9800; border-radius: 3px; background-color: #FFF3E0;")
            else:
                self.quality_label.setStyleSheet("padding: 5px; border: 1px solid #F44336; border-radius: 3px; background-color: #FFEBEE;")
                
        except Exception as e:
            print(f"Error updating overview: {e}")
            self.clear_overview()
    
    def clear_overview(self):
        """Clear all overview information"""
        for label in [self.rows_label, self.cols_label, self.memory_label, 
                     self.missing_label, self.duplicates_label, self.quality_label]:
            label.setText(label.text().split(':')[0] + ": -")
            label.setStyleSheet("padding: 5px; border: 1px solid #ddd; border-radius: 3px;")


class DataTypesWidget(QWidget):
    """Widget to display data types information"""
    
    def __init__(self):
        super().__init__()
        self.init_ui()
        
    def init_ui(self):
        """Initialize the user interface"""
        layout = QVBoxLayout()
        
        self.table = QTableWidget()
        self.table.setAlternatingRowColors(True)
        layout.addWidget(self.table)
        
        self.setLayout(layout)
    
    def update_data_types(self, df: pd.DataFrame):
        """Update the table with data types information"""
        if df is None or df.empty:
            self.table.setRowCount(0)
            self.table.setColumnCount(0)
            return
        
        try:
            column_info = DataAnalyzer.get_column_info(df)
            
            self.table.setRowCount(len(column_info))
            self.table.setColumnCount(6)
            self.table.setHorizontalHeaderLabels([
                "Column", "Data Type", "Non-Null", "Null Count", "Null %", "Unique Values"
            ])
            
            for i, col_info in enumerate(column_info):
                self.table.setItem(i, 0, QTableWidgetItem(col_info['name']))
                self.table.setItem(i, 1, QTableWidgetItem(col_info['dtype']))
                self.table.setItem(i, 2, QTableWidgetItem(str(col_info['non_null_count'])))
                self.table.setItem(i, 3, QTableWidgetItem(str(col_info['null_count'])))
                self.table.setItem(i, 4, QTableWidgetItem(f"{col_info['null_percentage']:.1f}%"))
                self.table.setItem(i, 5, QTableWidgetItem(str(col_info['unique_values'])))
            
            self.table.resizeColumnsToContents()
            
        except Exception as e:
            print(f"Error updating data types: {e}")


class StatisticsWidget(QWidget):
    """Widget to display statistical summary"""
    
    def __init__(self):
        super().__init__()
        self.init_ui()
        
    def init_ui(self):
        """Initialize the user interface"""
        layout = QVBoxLayout()
        
        self.table = QTableWidget()
        self.table.setAlternatingRowColors(True)
        layout.addWidget(self.table)
        
        self.setLayout(layout)
    
    def update_statistics(self, df: pd.DataFrame):
        """Update the table with statistical summary"""
        if df is None or df.empty:
            self.table.setRowCount(0)
            self.table.setColumnCount(0)
            return
        
        try:
            stats_df = DataAnalyzer.get_summary_statistics(df)
            
            if stats_df.empty:
                # No numeric columns
                self.table.setRowCount(1)
                self.table.setColumnCount(1)
                self.table.setHorizontalHeaderLabels(["Message"])
                self.table.setItem(0, 0, QTableWidgetItem("No numeric columns found"))
                return
            
            self.table.setRowCount(len(stats_df))
            self.table.setColumnCount(len(stats_df.columns))
            self.table.setHorizontalHeaderLabels([str(col) for col in stats_df.columns])
            self.table.setVerticalHeaderLabels([str(idx) for idx in stats_df.index])
            
            for i, row_idx in enumerate(stats_df.index):
                for j, col_idx in enumerate(stats_df.columns):
                    value = stats_df.loc[row_idx, col_idx]
                    formatted_value = DataFormatter.format_number(value, 3)
                    self.table.setItem(i, j, QTableWidgetItem(formatted_value))
            
            self.table.resizeColumnsToContents()
            
        except Exception as e:
            print(f"Error updating statistics: {e}")


class DataQualityWidget(QWidget):
    """Widget to display data quality issues"""
    
    def __init__(self):
        super().__init__()
        self.init_ui()
        
    def init_ui(self):
        """Initialize the user interface"""
        layout = QVBoxLayout()
        
        # Title
        title = QLabel("Data Quality Assessment")
        title.setFont(QFont("Arial", 12, QFont.Weight.Bold))
        layout.addWidget(title)
        
        # Issues text area
        self.issues_text = QTextEdit()
        self.issues_text.setMaximumHeight(200)
        self.issues_text.setReadOnly(True)
        layout.addWidget(self.issues_text)
        
        self.setLayout(layout)
    
    def update_quality_info(self, df: pd.DataFrame):
        """Update the quality information"""
        if df is None or df.empty:
            self.issues_text.setPlainText("No data to analyze")
            return
        
        try:
            quality_info = DataAnalyzer.detect_data_quality_issues(df)
            
            text_content = []
            
            # Overall quality
            summary = quality_info.get('summary', {})
            overall_quality = summary.get('overall_quality', 'Unknown')
            text_content.append(f"Overall Quality: {overall_quality}")
            text_content.append("")
            
            # Issues
            issues = quality_info.get('issues', [])
            if issues:
                text_content.append("🔴 Issues:")
                for issue in issues:
                    text_content.append(f"  • {issue}")
                text_content.append("")
            
            # Warnings
            warnings = quality_info.get('warnings', [])
            if warnings:
                text_content.append("🟡 Warnings:")
                for warning in warnings:
                    text_content.append(f"  • {warning}")
                text_content.append("")
            
            if not issues and not warnings:
                text_content.append("✅ No significant data quality issues detected!")
            
            self.issues_text.setPlainText("\n".join(text_content))
            
        except Exception as e:
            self.issues_text.setPlainText(f"Error analyzing data quality: {e}")


class DataPreviewWidget(QWidget):
    """Widget to display data preview with controls"""
    
    preview_rows_changed = pyqtSignal(int)
    
    def __init__(self):
        super().__init__()
        self.current_df = None
        self.init_ui()
        
    def init_ui(self):
        """Initialize the user interface"""
        layout = QVBoxLayout()
        
        # Controls
        controls_layout = QHBoxLayout()
        
        controls_layout.addWidget(QLabel("Preview rows:"))
        
        self.preview_spinbox = QSpinBox()
        self.preview_spinbox.setMinimum(1)
        self.preview_spinbox.setMaximum(1000)
        self.preview_spinbox.setValue(10)
        self.preview_spinbox.valueChanged.connect(self.on_preview_rows_changed)
        controls_layout.addWidget(self.preview_spinbox)
        
        controls_layout.addStretch()
        layout.addLayout(controls_layout)
        
        # Data table
        self.data_table = QTableWidget()
        self.data_table.setAlternatingRowColors(True)
        self.data_table.setSortingEnabled(True)
        layout.addWidget(self.data_table)
        
        self.setLayout(layout)
    
    def update_data(self, df: pd.DataFrame):
        """Update the preview with new data"""
        self.current_df = df
        self.update_preview()
    
    def on_preview_rows_changed(self):
        """Handle preview rows change"""
        self.update_preview()
        self.preview_rows_changed.emit(self.preview_spinbox.value())
    
    def update_preview(self):
        """Update the preview table"""
        if self.current_df is None or self.current_df.empty:
            self.data_table.setRowCount(0)
            self.data_table.setColumnCount(0)
            return
        
        try:
            preview_rows = self.preview_spinbox.value()
            preview_df = self.current_df.head(preview_rows)
            
            self.data_table.setRowCount(len(preview_df))
            self.data_table.setColumnCount(len(preview_df.columns))
            self.data_table.setHorizontalHeaderLabels([str(col) for col in preview_df.columns])
            
            for i in range(len(preview_df)):
                for j in range(len(preview_df.columns)):
                    value = preview_df.iloc[i, j]
                    display_value = str(value)
                    
                    # Truncate long strings
                    if len(display_value) > 50:
                        display_value = DataFormatter.truncate_string(display_value, 50)
                    
                    self.data_table.setItem(i, j, QTableWidgetItem(display_value))
            
            self.data_table.resizeColumnsToContents()
            
        except Exception as e:
            print(f"Error updating preview: {e}")


class DataInfoTabWidget(QTabWidget):
    """Tabbed widget containing all data information widgets"""
    
    def __init__(self):
        super().__init__()
        self.init_ui()
        
    def init_ui(self):
        """Initialize the user interface"""
        # Overview tab
        self.overview_widget = DatasetOverviewWidget()
        # self.addTab(self.overview_widget, "Overview")
        
        # Data types tab
        self.types_widget = DataTypesWidget()
        # self.addTab(self.types_widget, "Data Types")
        
        # Statistics tab
        self.stats_widget = StatisticsWidget()
        # self.addTab(self.stats_widget, "Statistics")
        
        # Quality tab
        self.quality_widget = DataQualityWidget()
        # self.addTab(self.quality_widget, "Quality")
        
        # Visualization tab
        self.viz_widget = VisualizationWidget()
        self.addTab(self.viz_widget, "Visualization")
        
        # Machine Learning tab
        self.ml_widget = MLAnalysisWidget()
        self.addTab(self.ml_widget, "Machine Learning")
    
    def update_all_info(self, df: pd.DataFrame, dataset_name: str = ""):
        """Update all tabs with new data"""
        self.overview_widget.update_overview(df)
        self.types_widget.update_data_types(df)
        self.stats_widget.update_statistics(df)
        self.quality_widget.update_quality_info(df)
        self.viz_widget.update_data(df)
        self.ml_widget.update_data(df)
    
    def clear_all_info(self):
        """Clear all information"""
        self.overview_widget.clear_overview()
        self.types_widget.update_data_types(None)
        self.stats_widget.update_statistics(None)
        self.quality_widget.update_quality_info(None)
        self.viz_widget.update_data(None)
        self.ml_widget.update_data(None)


class VisualizationWidget(QWidget):
    """Widget for data visualization using matplotlib"""
    
    def __init__(self):
        super().__init__()
        self.current_df = None
        self.figure = Figure(figsize=(8, 6))
        self.canvas = FigureCanvas(self.figure)
        self.init_ui()
    
    def init_ui(self):
        """Initialize the user interface"""
        layout = QVBoxLayout()
        
        # Controls panel
        controls_panel = QGroupBox("Plot Controls")
        controls_layout = QGridLayout()
        
        # Plot type selection
        controls_layout.addWidget(QLabel("Plot Type:"), 0, 0)
        self.plot_type_combo = QComboBox()
        self.plot_type_combo.addItems([
            "Scatter Plot",
            "Line Plot",
            "Bar Chart",
            "Histogram",
            "Box Plot",
            "Violin Plot",
            "Correlation Heatmap"
        ])
        self.plot_type_combo.currentTextChanged.connect(self.update_plot_options)
        controls_layout.addWidget(self.plot_type_combo, 0, 1)
        
        # X-axis selection
        controls_layout.addWidget(QLabel("X-axis:"), 1, 0)
        self.x_axis_combo = QComboBox()
        controls_layout.addWidget(self.x_axis_combo, 1, 1)
        
        # Y-axis selection
        controls_layout.addWidget(QLabel("Y-axis:"), 1, 2)
        self.y_axis_combo = QComboBox()
        controls_layout.addWidget(self.y_axis_combo, 1, 3)
        
        # Plot button
        self.plot_button = QPushButton("Generate Plot")
        self.plot_button.clicked.connect(self.generate_plot)
        self.plot_button.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50;
                color: white;
                border: none;
                padding: 8px 16px;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
            QPushButton:disabled {
                background-color: #cccccc;
            }
        """)
        controls_layout.addWidget(self.plot_button, 2, 0, 1, 4)
        
        controls_panel.setLayout(controls_layout)
        layout.addWidget(controls_panel)
        
        # Plot canvas
        layout.addWidget(self.canvas)
        
        self.setLayout(layout)
    
    def update_data(self, df: pd.DataFrame):
        """Update the widget with new data"""
        self.current_df = df
        self.update_column_selections()
        self.clear_plot()
    
    def update_column_selections(self):
        """Update column selection dropdowns based on current dataframe"""
        self.x_axis_combo.clear()
        self.y_axis_combo.clear()
        
        if self.current_df is not None:
            columns = list(self.current_df.columns)
            self.x_axis_combo.addItems(columns)
            self.y_axis_combo.addItems(columns)
            
            # Try to select numeric columns by default
            numeric_cols = self.current_df.select_dtypes(include=['int64', 'float64']).columns
            if len(numeric_cols) >= 2:
                self.x_axis_combo.setCurrentText(numeric_cols[0])
                self.y_axis_combo.setCurrentText(numeric_cols[1])
    
    def update_plot_options(self):
        """Update available options based on plot type"""
        plot_type = self.plot_type_combo.currentText()
        
        # Enable/disable Y-axis selection based on plot type
        self.y_axis_combo.setEnabled(plot_type not in ["Histogram"])
    
    def generate_plot(self):
        """Generate the selected plot type"""
        if self.current_df is None:
            return
        
        try:
            plot_type = self.plot_type_combo.currentText()
            x_col = self.x_axis_combo.currentText()
            y_col = self.y_axis_combo.currentText()
            
            # Clear previous plot
            self.figure.clear()
            ax = self.figure.add_subplot(111)
            
            if plot_type == "Scatter Plot":
                ax.scatter(self.current_df[x_col], self.current_df[y_col], alpha=0.5)
                ax.set_xlabel(x_col)
                ax.set_ylabel(y_col)
                
            elif plot_type == "Line Plot":
                ax.plot(self.current_df[x_col], self.current_df[y_col])
                ax.set_xlabel(x_col)
                ax.set_ylabel(y_col)
                
            elif plot_type == "Bar Chart":
                self.current_df.plot(kind='bar', x=x_col, y=y_col, ax=ax)
                ax.set_xlabel(x_col)
                ax.set_ylabel(y_col)
                
            elif plot_type == "Histogram":
                ax.hist(self.current_df[x_col], bins=30)
                ax.set_xlabel(x_col)
                ax.set_ylabel("Frequency")
                
            elif plot_type == "Box Plot":
                self.current_df.boxplot(column=y_col, by=x_col, ax=ax)
                ax.set_xlabel(x_col)
                ax.set_ylabel(y_col)
                
            elif plot_type == "Violin Plot":
                ax.violinplot(self.current_df[y_col])
                ax.set_xlabel(x_col)
                ax.set_ylabel(y_col)
                
            elif plot_type == "Correlation Heatmap":
                numeric_df = self.current_df.select_dtypes(include=['int64', 'float64'])
                correlation = numeric_df.corr()
                im = ax.imshow(correlation)
                self.figure.colorbar(im)
                ax.set_xticks(range(len(correlation.columns)))
                ax.set_yticks(range(len(correlation.columns)))
                ax.set_xticklabels(correlation.columns, rotation=45, ha='right')
                ax.set_yticklabels(correlation.columns)
            
            self.figure.tight_layout()
            self.canvas.draw()
            
        except Exception as e:
            print(f"Error generating plot: {e}")
    
    def clear_plot(self):
        """Clear the current plot"""
        self.figure.clear()
        self.canvas.draw()


class MLAnalysisWidget(QWidget):
    """Widget for machine learning analysis"""
    
    def __init__(self):
        super().__init__()
        self.current_df = None
        self.cluster_figure = None
        self.cluster_canvas = None
        self.init_ui()
    
    def init_ui(self):
        """Initialize the user interface"""
        layout = QVBoxLayout()
        
        # Algorithm selection
        algo_group = QGroupBox("Algorithm Selection")
        algo_layout = QGridLayout()
        
        algo_layout.addWidget(QLabel("Algorithm:"), 0, 0)
        self.algo_combo = QComboBox()
        self.algo_combo.addItems([
            "Linear Regression",
            "Decision Tree",
            "K-Means Clustering",
            "Agglomerative Clustering",
            "DBSCAN",
            "Naive Bayes"
        ])
        self.algo_combo.currentTextChanged.connect(self.update_parameter_controls)
        algo_layout.addWidget(self.algo_combo, 0, 1)
        
        # Analysis type selection
        algo_layout.addWidget(QLabel("Analysis Type:"), 1, 0)
        self.analysis_combo = QComboBox()
        self.analysis_combo.addItems([
            "Basic Analysis",
            "Cross-Validation",
            "Hyperparameter Tuning",
            "Learning Curves",
            "Advanced Metrics"
        ])
        self.analysis_combo.currentTextChanged.connect(self.update_parameter_controls)
        algo_layout.addWidget(self.analysis_combo, 1, 1)
        
        algo_group.setLayout(algo_layout)
        layout.addWidget(algo_group)
        
        # Parameter controls
        self.param_group = QGroupBox("Algorithm Parameters")
        self.param_layout = QGridLayout()
        
        # Target column selection
        self.target_label = QLabel("Target Column:")
        self.param_layout.addWidget(self.target_label, 0, 0)
        self.target_combo = QComboBox()
        self.param_layout.addWidget(self.target_combo, 0, 1)
        
        # Feature selection
        features_label = QLabel("Features:")
        self.param_layout.addWidget(features_label, 1, 0)
        self.features_text = QTextEdit()
        self.features_text.setPlaceholderText("Leave empty to use all numeric columns")
        self.features_text.setMaximumHeight(60)
        self.param_layout.addWidget(self.features_text, 1, 1)
        
        # Algorithm specific parameters
        self.test_size_label = QLabel("Test Size:")
        self.test_size_spin = QSpinBox()
        self.test_size_spin.setRange(10, 40)
        self.test_size_spin.setValue(20)
        self.test_size_spin.setSuffix("%")
        
        self.max_depth_label = QLabel("Max Depth:")
        self.max_depth_spin = QSpinBox()
        self.max_depth_spin.setRange(1, 20)
        self.max_depth_spin.setValue(5)
        
        self.n_clusters_label = QLabel("Number of Clusters:")
        self.n_clusters_spin = QSpinBox()
        self.n_clusters_spin.setRange(2, 10)
        self.n_clusters_spin.setValue(3)

        # Agglomerative-specific parameters
        self.linkage_label = QLabel("Linkage:")
        self.linkage_combo = QComboBox()
        self.linkage_combo.addItems(["ward", "average", "complete"])
        self.linkage_combo.currentTextChanged.connect(self.update_parameter_controls)
        
        self.metric_label = QLabel("Distance Metric:")
        self.metric_combo = QComboBox()
        self.metric_combo.addItems(["euclidean", "manhattan", "cosine"])

        # DBSCAN-specific parameters
        self.eps_label = QLabel("Epsilon (eps):")
        self.eps_spin = QDoubleSpinBox()
        self.eps_spin.setRange(0.01, 10.0)
        self.eps_spin.setDecimals(2)
        self.eps_spin.setSingleStep(0.05)
        self.eps_spin.setValue(0.50)
        
        self.min_samples_label = QLabel("Min Samples:")
        self.min_samples_spin = QSpinBox()
        self.min_samples_spin.setRange(2, 100)
        self.min_samples_spin.setValue(5)

        # Naive Bayes-specific parameters
        self.nb_variant_label = QLabel("Naive Bayes Type:")
        self.nb_variant_combo = QComboBox()
        self.nb_variant_combo.addItems(["Gaussian", "Bernoulli", "Multinomial"])
        self.nb_variant_combo.currentTextChanged.connect(self.update_parameter_controls)
        
        self.nb_alpha_label = QLabel("Alpha (smoothing):")
        self.nb_alpha_spin = QDoubleSpinBox()
        self.nb_alpha_spin.setRange(0.01, 10.0)
        self.nb_alpha_spin.setDecimals(2)
        self.nb_alpha_spin.setSingleStep(0.05)
        self.nb_alpha_spin.setValue(1.00)
        
        # Cross-validation parameters
        self.cv_folds_label = QLabel("CV Folds:")
        self.cv_folds_spin = QSpinBox()
        self.cv_folds_spin.setRange(2, 10)
        self.cv_folds_spin.setValue(5)
        
        # Hyperparameter tuning parameters
        self.search_method_label = QLabel("Search Method:")
        self.search_method_combo = QComboBox()
        self.search_method_combo.addItems(["Grid Search", "Random Search"])
        
        self.n_iter_label = QLabel("Random Search Iterations:")
        self.n_iter_spin = QSpinBox()
        self.n_iter_spin.setRange(5, 50)
        self.n_iter_spin.setValue(10)
        
        # Add all controls to layout
        self.param_layout.addWidget(self.test_size_label, 2, 0)
        self.param_layout.addWidget(self.test_size_spin, 2, 1)
        self.param_layout.addWidget(self.max_depth_label, 3, 0)
        self.param_layout.addWidget(self.max_depth_spin, 3, 1)
        self.param_layout.addWidget(self.n_clusters_label, 4, 0)
        self.param_layout.addWidget(self.n_clusters_spin, 4, 1)
        self.param_layout.addWidget(self.linkage_label, 5, 0)
        self.param_layout.addWidget(self.linkage_combo, 5, 1)
        self.param_layout.addWidget(self.metric_label, 6, 0)
        self.param_layout.addWidget(self.metric_combo, 6, 1)
        self.param_layout.addWidget(self.eps_label, 7, 0)
        self.param_layout.addWidget(self.eps_spin, 7, 1)
        self.param_layout.addWidget(self.min_samples_label, 8, 0)
        self.param_layout.addWidget(self.min_samples_spin, 8, 1)
        self.param_layout.addWidget(self.nb_variant_label, 9, 0)
        self.param_layout.addWidget(self.nb_variant_combo, 9, 1)
        self.param_layout.addWidget(self.nb_alpha_label, 10, 0)
        self.param_layout.addWidget(self.nb_alpha_spin, 10, 1)
        self.param_layout.addWidget(self.cv_folds_label, 11, 0)
        self.param_layout.addWidget(self.cv_folds_spin, 11, 1)
        self.param_layout.addWidget(self.search_method_label, 12, 0)
        self.param_layout.addWidget(self.search_method_combo, 12, 1)
        self.param_layout.addWidget(self.n_iter_label, 13, 0)
        self.param_layout.addWidget(self.n_iter_spin, 13, 1)
        
        self.param_group.setLayout(self.param_layout)
        layout.addWidget(self.param_group)
        
        # Run button
        self.run_button = QPushButton("Run Analysis")
        self.run_button.clicked.connect(self.run_analysis)
        self.run_button.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50;
                color: white;
                border: none;
                padding: 8px 16px;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
            QPushButton:disabled {
                background-color: #cccccc;
            }
        """)
        layout.addWidget(self.run_button)
        
        # Results display
        results_group = QGroupBox("Analysis Results")
        results_layout = QVBoxLayout()
        
        self.results_text = QTextEdit()
        self.results_text.setReadOnly(True)
        results_layout.addWidget(self.results_text)
        
        results_group.setLayout(results_layout)
        layout.addWidget(results_group)
        
        # Cluster visualization (hidden by default)
        self.viz_group = QGroupBox("Cluster Visualization")
        self.viz_group.setVisible(False)
        viz_layout = QVBoxLayout()
        
        # Create matplotlib figure and canvas for cluster plots
        self.cluster_figure = Figure(figsize=(8, 6))
        self.cluster_canvas = FigureCanvas(self.cluster_figure)
        viz_layout.addWidget(self.cluster_canvas)
        
        self.viz_group.setLayout(viz_layout)
        layout.addWidget(self.viz_group)
        
        self.setLayout(layout)
        self.update_parameter_controls()
    
    def update_data(self, df: pd.DataFrame):
        """Update the widget with new data"""
        self.current_df = df
        self.update_column_selections()
        self.clear_results()
    
    def update_column_selections(self):
        """Update column selection dropdowns"""
        self.target_combo.clear()
        
        if self.current_df is not None:
            columns = list(self.current_df.columns)
            self.target_combo.addItems(columns)
            
            # Try to select numeric column by default
            numeric_cols = self.current_df.select_dtypes(include=['int64', 'float64']).columns
            if len(numeric_cols) > 0:
                self.target_combo.setCurrentText(numeric_cols[0])
    
    def update_parameter_controls(self):
        """Update visible parameters based on selected algorithm and analysis type"""
        algorithm = self.algo_combo.currentText()
        analysis_type = self.analysis_combo.currentText()
        
        # Basic algorithm-based visibility
        is_kmeans = algorithm == "K-Means Clustering"
        is_agglomerative = algorithm == "Agglomerative Clustering"
        is_dbscan = algorithm == "DBSCAN"
        is_naive_bayes = algorithm == "Naive Bayes"
        is_clustering = is_kmeans or is_agglomerative or is_dbscan
        is_tree = algorithm == "Decision Tree"
        needs_target = not is_clustering
        
        # Show/hide target column selection
        self.target_label.setVisible(needs_target)
        self.target_combo.setVisible(needs_target)
        
        # Show/hide basic parameters
        show_test_size = needs_target and analysis_type in ["Basic Analysis", "Advanced Metrics"]
        self.test_size_label.setVisible(show_test_size)
        self.test_size_spin.setVisible(show_test_size)
        
        # Algorithm-specific parameters
        self.max_depth_label.setVisible(is_tree)
        self.max_depth_spin.setVisible(is_tree)
        self.n_clusters_label.setVisible(is_kmeans or is_agglomerative)
        self.n_clusters_spin.setVisible(is_kmeans or is_agglomerative)
        self.linkage_label.setVisible(is_agglomerative)
        self.linkage_combo.setVisible(is_agglomerative)
        self.metric_label.setVisible(is_agglomerative or is_dbscan)
        self.metric_combo.setVisible(is_agglomerative or is_dbscan)
        self.eps_label.setVisible(is_dbscan)
        self.eps_spin.setVisible(is_dbscan)
        self.min_samples_label.setVisible(is_dbscan)
        self.min_samples_spin.setVisible(is_dbscan)
        self.nb_variant_label.setVisible(is_naive_bayes)
        self.nb_variant_combo.setVisible(is_naive_bayes)
        self.nb_alpha_label.setVisible(is_naive_bayes)
        self.nb_alpha_spin.setVisible(is_naive_bayes)
        
        # Cross-validation parameters
        show_cv = analysis_type in ["Cross-Validation", "Hyperparameter Tuning", "Learning Curves"]
        self.cv_folds_label.setVisible(show_cv)
        self.cv_folds_spin.setVisible(show_cv)
        
        # Hyperparameter tuning parameters
        show_hp = analysis_type == "Hyperparameter Tuning"
        self.search_method_label.setVisible(show_hp)
        self.search_method_combo.setVisible(show_hp)
        
        # Random search iterations (only for random search)
        show_iter = show_hp and self.search_method_combo.currentText() == "Random Search"
        self.n_iter_label.setVisible(show_iter)
        self.n_iter_spin.setVisible(show_iter)
        
        # Ward linkage requires Euclidean metric
        if is_agglomerative and self.linkage_combo.currentText() == "ward":
            self.metric_combo.setCurrentText("euclidean")
            self.metric_combo.setEnabled(False)
        else:
            self.metric_combo.setEnabled(True)

        if is_naive_bayes and self.nb_variant_combo.currentText() == "Gaussian":
            self.nb_alpha_spin.setEnabled(False)
        else:
            self.nb_alpha_spin.setEnabled(True)

        # Connect search method change to update iterations visibility
        self.search_method_combo.currentTextChanged.connect(
            lambda: self.update_parameter_controls()
        )
    
    def run_analysis(self):
        """Run the selected machine learning analysis"""
        if self.current_df is None:
            self.results_text.setPlainText("No data loaded")
            return
        
        try:
            algorithm = self.algo_combo.currentText()
            analysis_type = self.analysis_combo.currentText()
            features_text = self.features_text.toPlainText().strip()
            features = [f.strip() for f in features_text.split(',')] if features_text else None
            
            # Map GUI algorithm names to method names
            algo_map = {
                "Linear Regression": "linear_regression",
                "Decision Tree": "decision_tree",
                "K-Means Clustering": "kmeans",
                "Agglomerative Clustering": "agglomerative",
                "DBSCAN": "dbscan",
                "Naive Bayes": "naive_bayes"
            }
            algo_key = algo_map.get(algorithm)
            
            results = None
            
            if analysis_type == "Basic Analysis":
                # Use original analysis methods
                if algorithm == "Linear Regression":
                    results = MLAnalyzer.linear_regression_analysis(
                        self.current_df,
                        self.target_combo.currentText(),
                        features=features,
                        test_size=self.test_size_spin.value() / 100.0
                    )
                elif algorithm == "Decision Tree":
                    results = MLAnalyzer.decision_tree_analysis(
                        self.current_df,
                        self.target_combo.currentText(),
                        features=features,
                        test_size=self.test_size_spin.value() / 100.0,
                        max_depth=self.max_depth_spin.value()
                    )
                elif algorithm == "K-Means Clustering":
                    results = MLAnalyzer.kmeans_analysis(
                        self.current_df,
                        features=features,
                        n_clusters=self.n_clusters_spin.value()
                    )
                elif algorithm == "Agglomerative Clustering":
                    results = MLAnalyzer.agglomerative_analysis(
                        self.current_df,
                        features=features,
                        n_clusters=self.n_clusters_spin.value(),
                        linkage=self.linkage_combo.currentText(),
                        metric=self.metric_combo.currentText()
                    )
                elif algorithm == "DBSCAN":
                    results = MLAnalyzer.dbscan_analysis(
                        self.current_df,
                        features=features,
                        eps=self.eps_spin.value(),
                        min_samples=self.min_samples_spin.value(),
                        metric=self.metric_combo.currentText()
                    )
                elif algorithm == "Naive Bayes":
                    results = MLAnalyzer.naive_bayes_analysis(
                        self.current_df,
                        self.target_combo.currentText(),
                        features=features,
                        test_size=self.test_size_spin.value() / 100.0,
                        variant=self.nb_variant_combo.currentText().lower(),
                        alpha=self.nb_alpha_spin.value()
                    )
            
            elif analysis_type == "Cross-Validation":
                if algorithm in ["Linear Regression", "Decision Tree", "Naive Bayes"]:
                    results = MLAnalyzer.cross_validation_analysis(
                        self.current_df,
                        self.target_combo.currentText(),
                        algorithm=algo_key,
                        features=features,
                        cv_folds=self.cv_folds_spin.value(),
                        max_depth=self.max_depth_spin.value() if algorithm == "Decision Tree" else None,
                        variant=self.nb_variant_combo.currentText().lower() if algorithm == "Naive Bayes" else None,
                        alpha=self.nb_alpha_spin.value() if algorithm == "Naive Bayes" else None
                    )
                else:
                    results = {'error': 'Cross-validation not applicable to clustering'}
                    
            elif analysis_type == "Hyperparameter Tuning":
                if algorithm in ["Linear Regression", "Decision Tree"]:
                    search_method = 'grid' if self.search_method_combo.currentText() == "Grid Search" else 'random'
                    results = MLAnalyzer.hyperparameter_tuning(
                        self.current_df,
                        self.target_combo.currentText(),
                        algorithm=algo_key,
                        features=features,
                        search_method=search_method,
                        cv_folds=self.cv_folds_spin.value(),
                        n_iter=self.n_iter_spin.value()
                    )
                else:
                    results = {'error': 'Hyperparameter tuning not implemented for this algorithm'}
                    
            elif analysis_type == "Learning Curves":
                if algorithm in ["Linear Regression", "Decision Tree"]:
                    results = MLAnalyzer.learning_curves_analysis(
                        self.current_df,
                        self.target_combo.currentText(),
                        algorithm=algo_key,
                        features=features,
                        cv_folds=self.cv_folds_spin.value()
                    )
                else:
                    results = {'error': 'Learning curves not implemented for this algorithm'}
                    
            elif analysis_type == "Advanced Metrics":
                if algorithm == "Decision Tree":
                    results = MLAnalyzer.advanced_classification_metrics(
                        self.current_df,
                        self.target_combo.currentText(),
                        features=features,
                        test_size=self.test_size_spin.value() / 100.0
                    )
                else:
                    results = {'error': 'Advanced metrics currently only available for Decision Tree'}
            
            # Format and display results
            if results:
                if 'error' in results:
                    self.results_text.setPlainText(f"Error: {results['error']}")
                    self.viz_group.setVisible(False)
                else:
                    formatted_results = self.format_analysis_results(results, analysis_type, algorithm)
                    self.results_text.setPlainText(formatted_results)
                    
                    # Create cluster visualization for clustering algorithms
                    if algorithm in ["K-Means Clustering", "Agglomerative Clustering", "DBSCAN"] and 'visualization' in results:
                        self.create_cluster_plot(results, algorithm)
                    else:
                        self.viz_group.setVisible(False)
            else:
                self.results_text.setPlainText("No results returned.")
                self.viz_group.setVisible(False)
            
        except Exception as e:
            self.results_text.setPlainText(f"Error running analysis: {str(e)}")
    
    def format_analysis_results(self, results: dict, analysis_type: str, algorithm: str) -> str:
        """Format analysis results for display"""
        lines = [f"Analysis: {analysis_type}", f"Algorithm: {algorithm}", ""]
        
        if analysis_type == "Cross-Validation":
            lines.extend([
                f"Cross-Validation Method: {results.get('cv_method', 'N/A')}",
                f"Number of Folds: {results.get('n_folds', 'N/A')}",
                f"Mean Score: {results.get('mean_score', 0):.4f}",
                f"Standard Deviation: {results.get('std_score', 0):.4f}",
                f"95% Confidence Interval: [{results.get('confidence_interval_95', [0,0])[0]:.4f}, {results.get('confidence_interval_95', [0,0])[1]:.4f}]",
                "",
                "Individual Fold Results:"
            ])
            for fold in results.get('fold_details', []):
                if 'accuracy' in fold:
                    lines.append(f"  Fold {fold['fold']}: Accuracy = {fold['accuracy']:.4f}")
                else:
                    lines.append(f"  Fold {fold['fold']}: R² = {fold['r2_score']:.4f}, MSE = {fold['mse']:.4f}")
                    
        elif analysis_type == "Hyperparameter Tuning":
            lines.extend([
                f"Search Method: {results.get('search_method', 'N/A')}",
                f"Best Score: {results.get('best_score', 0):.4f}",
                f"Best Parameters: {results.get('best_params', {})}",
                f"Candidates Evaluated: {results.get('n_candidates', 0)}",
                "",
                "Top 5 Parameter Combinations:"
            ])
            for i, param_combo in enumerate(results.get('top_5_params', [])[:5], 1):
                lines.append(f"  {i}. Score: {param_combo['mean_score']:.4f} ± {param_combo['std_score']:.4f}")
                lines.append(f"     Params: {param_combo['params']}")
                
        elif analysis_type == "Learning Curves":
            lines.extend([
                f"Final Training Score: {results.get('final_train_score', 0):.4f}",
                f"Final Validation Score: {results.get('final_val_score', 0):.4f}",
                f"Performance Gap: {results.get('performance_gap', 0):.4f}",
                f"Diagnosis: {results.get('diagnosis', 'Unknown')}",
                "",
                "📊 Learning Curve Data:",
                "Training sizes used: " + str([int(x) for x in results.get('train_sizes', [])]),
                "Training scores: " + str([f"{x:.3f}" for x in results.get('train_scores_mean', [])]),
                "Validation scores: " + str([f"{x:.3f}" for x in results.get('val_scores_mean', [])])
            ])
            
        elif analysis_type == "Advanced Metrics":
            lines.extend([
                f"Overall Accuracy: {results.get('accuracy', 0):.4f}",
                f"Number of Classes: {results.get('n_classes', 0)}",
                "",
                "📊 Averaged Metrics:",
                f"  Macro Avg - Precision: {results.get('macro_avg_precision', 0):.4f}, Recall: {results.get('macro_avg_recall', 0):.4f}, F1: {results.get('macro_avg_f1', 0):.4f}",
                f"  Weighted Avg - Precision: {results.get('weighted_avg_precision', 0):.4f}, Recall: {results.get('weighted_avg_recall', 0):.4f}, F1: {results.get('weighted_avg_f1', 0):.4f}",
                ""
            ])
            if 'roc_auc' in results and results['roc_auc'] != 'N/A':
                lines.append(f"ROC AUC Score: {results['roc_auc']:.4f}")
            
            lines.extend(["", "📋 Per-Class Metrics:"])
            for class_metric in results.get('class_metrics', []):
                lines.append(f"  Class {class_metric['class']}: Precision={class_metric['precision']:.3f}, "
                           f"Recall={class_metric['recall']:.3f}, F1={class_metric['f1_score']:.3f}")
                           
        else:  # Basic Analysis
            if 'r2_score' in results:  # Regression
                lines.extend([
                    f"R² Score: {results.get('r2_score', 0):.4f}",
                    f"Mean Squared Error: {results.get('mse', 0):.4f}",
                    "",
                    "Feature Importance:"
                ])
                for feat, imp in sorted(results.get('feature_importance', {}).items(), 
                                      key=lambda x: abs(x[1]), reverse=True):
                    lines.append(f"  • {feat}: {imp:.4f}")
            elif 'accuracy' in results:  # Classification
                lines.extend([
                    f"Accuracy: {results.get('accuracy', 0):.4f}",
                    f"Number of Classes: {results.get('n_classes', 0)}",
                ])
                feature_importance = results.get('feature_importance', {})
                if feature_importance:
                    lines.extend([
                        "",
                        "Feature Importance:"
                    ])
                    for feat, imp in sorted(feature_importance.items(), 
                                          key=lambda x: x[1], reverse=True):
                        lines.append(f"  • {feat}: {imp:.4f}")
            elif 'silhouette_score' in results:  # Clustering
                silhouette_value = results.get('silhouette_score', None)
                if isinstance(silhouette_value, (int, float)):
                    silhouette_text = f"{silhouette_value:.4f}"
                else:
                    silhouette_text = "N/A"
                
                cluster_header = [
                    f"Number of Clusters: {results.get('n_clusters', 0)}",
                    f"Silhouette Score: {silhouette_text}"
                ]
                if results.get('linkage'):
                    cluster_header.append(f"Linkage: {results.get('linkage')}")
                if results.get('metric'):
                    cluster_header.append(f"Distance Metric: {results.get('metric')}")
                if results.get('eps') is not None:
                    cluster_header.append(f"Epsilon (eps): {results.get('eps')}")
                if results.get('min_samples') is not None:
                    cluster_header.append(f"Min Samples: {results.get('min_samples')}")
                cluster_header.extend([
                    f"Features Used: {', '.join(results.get('features_used', []))}",
                    "",
                    "Cluster Sizes:"
                ])
                lines.extend(cluster_header)
                for cluster, size in results.get('cluster_sizes', {}).items():
                    lines.append(f"  • {cluster}: {size}")
                if results.get('noise_count') is not None:
                    lines.extend([
                        "",
                        f"Noise Points: {results.get('noise_count', 0)}",
                        f"Core Points: {results.get('core_count', 0)}",
                        f"Boundary Points: {results.get('boundary_count', 0)}"
                    ])
                
                # Add visualization info if available
                viz_data = results.get('visualization', {})
                if viz_data:
                    dimensionality = "2D"
                    if viz_data.get('pca_used'):
                        n_features = len(results.get('features_used', []))
                        dimensionality = f"PCA reduced from {n_features}D to 2D"
                    lines.extend([
                        "",
                        "📊 Visualization:",
                        f"  • Dimensionality: {dimensionality}",
                    ])
                    
                    if viz_data.get('pca_used'):
                        explained_var = viz_data.get('explained_variance', [0, 0])
                        lines.append(f"  • Variance Explained: {sum(explained_var):.1f}% (PC1: {explained_var[0]:.1f}%, PC2: {explained_var[1]:.1f}%)")
                    
                    lines.append("  • Interactive cluster plot shown below with centroids marked")
                    
                    if viz_data.get('pca_used'):
                        lines.extend([
                            "",
                            "ℹ️  Note: High-dimensional data visualized using PCA.",
                            "   The plot shows the best 2D projection of your clusters."
                        ])
        
        return '\n'.join(lines)
    
    def clear_results(self):
        """Clear the results display"""
        self.results_text.clear()
        self.viz_group.setVisible(False)
        if self.cluster_figure:
            self.cluster_figure.clear()
            self.cluster_canvas.draw()
    
    def create_cluster_plot(self, results: Dict[str, Any], algorithm_label: Optional[str] = None):
        """Create and display cluster visualization"""
        try:
            viz_data = results.get('visualization', {})
            if not viz_data or 'coordinates' not in viz_data:
                return
            
            # Get visualization data
            coordinates = np.array(viz_data['coordinates'])
            cluster_centers = np.array(viz_data['cluster_centers'])
            cluster_labels = np.array(viz_data['cluster_labels'])
            component_names = viz_data['component_names']
            pca_used = viz_data['pca_used']
            explained_variance = viz_data['explained_variance']
            
            # Clear previous plot
            self.cluster_figure.clear()
            ax = self.cluster_figure.add_subplot(111)
            
            algo_name = algorithm_label or results.get('algorithm', 'Clustering')
            is_dbscan = algo_name == "DBSCAN" or results.get('algorithm') == "DBSCAN"
            
            # Define colors for clusters (exclude noise label -1)
            unique_labels = sorted([lbl for lbl in np.unique(cluster_labels) if lbl != -1])
            colors = plt.cm.Set1(np.linspace(0, 1, max(len(unique_labels), 1)))
            
            if is_dbscan:
                core_mask = np.array(results.get('core_samples', [False] * len(cluster_labels)))
                boundary_mask = np.array(results.get('boundary_samples', [False] * len(cluster_labels)))
                noise_mask = np.array(results.get('noise_samples', cluster_labels == -1))
                
                # Plot clusters with core/boundary distinction
                for idx, label in enumerate(unique_labels):
                    label_mask = cluster_labels == label
                    core_label_mask = label_mask & core_mask
                    boundary_label_mask = label_mask & boundary_mask
                    
                    if np.any(core_label_mask):
                        ax.scatter(
                            coordinates[core_label_mask, 0],
                            coordinates[core_label_mask, 1],
                            c=[colors[idx]],
                            label=f'Cluster {label}',
                            alpha=0.8,
                            s=70
                        )
                    if np.any(boundary_label_mask):
                        ax.scatter(
                            coordinates[boundary_label_mask, 0],
                            coordinates[boundary_label_mask, 1],
                            c=[colors[idx]],
                            alpha=0.5,
                            s=40
                        )
                
                # Plot noise points
                if np.any(noise_mask):
                    ax.scatter(
                        coordinates[noise_mask, 0],
                        coordinates[noise_mask, 1],
                        c='lightgray',
                        marker='x',
                        alpha=0.7,
                        s=40,
                        label='Noise'
                    )
            else:
                # Plot data points
                for idx, label in enumerate(unique_labels):
                    cluster_mask = cluster_labels == label
                    ax.scatter(
                        coordinates[cluster_mask, 0], 
                        coordinates[cluster_mask, 1],
                        c=[colors[idx]], 
                        label=f'Cluster {label}',
                        alpha=0.7,
                        s=50
                    )
                
                # Plot cluster centers
                if cluster_centers.size > 0:
                    ax.scatter(
                        cluster_centers[:, 0], 
                        cluster_centers[:, 1],
                        c='black', 
                        marker='x', 
                        s=200, 
                        linewidths=3,
                        label='Centroids'
                    )
            
            # Set labels and title
            ax.set_xlabel(component_names[0])
            ax.set_ylabel(component_names[1])
            
            title = f"{algo_name} Results (n_clusters={results['n_clusters']})"
            if pca_used:
                title += f"\nPCA Visualization ({explained_variance[0]:.1f}% + {explained_variance[1]:.1f}% = {sum(explained_variance):.1f}% variance)"
            ax.set_title(title)
            
            # Add legend
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            # Add silhouette score as text
            silhouette_score = results.get('silhouette_score', None)
            if isinstance(silhouette_score, (int, float)):
                silhouette_text = f"{silhouette_score:.3f}"
            else:
                silhouette_text = "N/A"
            ax.text(0.02, 0.98, f'Silhouette Score: {silhouette_text}', 
                   transform=ax.transAxes, fontsize=10, 
                   verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            
            self.cluster_figure.tight_layout()
            self.cluster_canvas.draw()
            
            # Show the visualization group
            self.viz_group.setVisible(True)
            
        except Exception as e:
            print(f"Error creating cluster plot: {str(e)}")
            import traceback
            traceback.print_exc()
