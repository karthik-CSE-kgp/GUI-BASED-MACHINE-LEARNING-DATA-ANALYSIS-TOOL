"""
Custom GUI Widgets

This module contains custom PyQt6 widgets for the data analysis application.
"""

from typing import Optional, Dict, Any, List
import pandas as pd
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, 
                            QTableWidget, QTableWidgetItem, QGroupBox, 
                            QGridLayout, QTabWidget, QSpinBox, QTextEdit,
                            QScrollArea, QFrame, QProgressBar, QSplitter)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFont, QPalette, QColor

from ..utils.data_analyzer import DataAnalyzer, DataFormatter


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
        self.preview_spinbox.setMinimum(5)
        self.preview_spinbox.setMaximum(100)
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
        
        # # Data types tab
        self.types_widget = DataTypesWidget()
        # self.addTab(self.types_widget, "Data Types")
        
        # # Statistics tab
        self.stats_widget = StatisticsWidget()
        # self.addTab(self.stats_widget, "Statistics")
        
        # # Quality tab
        self.quality_widget = DataQualityWidget()
        # self.addTab(self.quality_widget, "Quality")
    
    def update_all_info(self, df: pd.DataFrame, dataset_name: str = ""):
        """Update all tabs with new data"""
        self.overview_widget.update_overview(df)
        self.types_widget.update_data_types(df)
        self.stats_widget.update_statistics(df)
        self.quality_widget.update_quality_info(df)
    
    def clear_all_info(self):
        """Clear all information"""
        self.overview_widget.clear_overview()
        self.types_widget.update_data_types(None)
        self.stats_widget.update_statistics(None)
        self.quality_widget.update_quality_info(None) 