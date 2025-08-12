"""
Main Window Module

This module contains the main application window and dataset loading controls.
"""

from typing import Optional
import pandas as pd
from PyQt6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                            QLabel, QPushButton, QComboBox, QGroupBox, 
                            QFileDialog, QMessageBox, QCheckBox, QSplitter,
                            QGridLayout, QApplication)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt6.QtGui import QFont, QAction, QIcon

from ..data.dataset_loader import DatasetLoader, DatasetSource
from .widgets import DataInfoTabWidget, DataPreviewWidget


class DataLoadingThread(QThread):
    """Thread for loading datasets without blocking the UI"""
    
    data_loaded = pyqtSignal(object, str)  # DataFrame, description
    error_occurred = pyqtSignal(str)  # error message
    
    def __init__(self, loader_func, *args, **kwargs):
        super().__init__()
        self.loader_func = loader_func
        self.args = args
        self.kwargs = kwargs
    
    def run(self):
        """Run the data loading operation"""
        try:
            result = self.loader_func(*self.args, **self.kwargs)
            if isinstance(result, tuple) and len(result) == 2:
                df, description = result
                if df is not None:
                    self.data_loaded.emit(df, description)
                else:
                    self.error_occurred.emit(description or "Unknown error")
            else:
                self.error_occurred.emit("Invalid result from data loader")
        except Exception as e:
            self.error_occurred.emit(str(e))


class DatasetLoadingPanel(QWidget):
    """Panel containing all dataset loading controls"""
    
    dataset_loaded = pyqtSignal(object, str)  # DataFrame, description
    loading_started = pyqtSignal()
    loading_finished = pyqtSignal()
    
    def __init__(self):
        super().__init__()
        self.csv_file_path = None
        self.loading_thread = None
        self.init_ui()
        
    def init_ui(self):
        """Initialize the user interface"""
        layout = QVBoxLayout()
        
        # Title
        title = QLabel("Dataset Loader")
        title.setFont(QFont("Arial", 14, QFont.Weight.Bold))
        layout.addWidget(title)
        
        # Dataset source selection
        self.create_source_selection(layout)
        
        # Standard datasets group
        self.create_standard_datasets_group(layout)
        
        # # CSV upload group
        self.create_csv_upload_group(layout)
        
        layout.addStretch()
        self.setLayout(layout)
        
        # # Initialize UI state
        # self.on_source_changed()
    
    def create_source_selection(self, parent_layout):
        """Create data source selection controls"""
        source_group = QGroupBox("Data Source")
        source_layout = QVBoxLayout()
        
        self.source_combo = QComboBox()
        self.source_combo.addItems(["Select Source", "Standard Library Datasets", "Upload CSV File"])
        self.source_combo.currentTextChanged.connect(self.on_source_changed)
        source_layout.addWidget(self.source_combo)
        
        source_group.setLayout(source_layout)
        parent_layout.addWidget(source_group)
    
    def create_standard_datasets_group(self, parent_layout):
        """Create standard datasets loading controls"""
        self.std_datasets_group = QGroupBox("Standard Datasets")
        std_layout = QVBoxLayout()
        
        # Library selection
        library_layout = QHBoxLayout()
        library_layout.addWidget(QLabel("Library:"))
        
        self.library_combo = QComboBox()
        self.library_combo.addItems(["Scikit-learn", "Seaborn"])
        self.library_combo.currentTextChanged.connect(self.on_library_changed)
        library_layout.addWidget(self.library_combo)
        std_layout.addLayout(library_layout)
        
        # Dataset selection
        dataset_layout = QHBoxLayout()
        dataset_layout.addWidget(QLabel("Dataset:"))
        
        self.dataset_combo = QComboBox()
        dataset_layout.addWidget(self.dataset_combo)
        std_layout.addLayout(dataset_layout)
        
        # Load button
        self.load_std_btn = QPushButton("Load Dataset")
        self.load_std_btn.clicked.connect(self.load_standard_dataset)
        self.load_std_btn.setStyleSheet("""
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
        std_layout.addWidget(self.load_std_btn)
        
        self.std_datasets_group.setLayout(std_layout)
        self.std_datasets_group.setVisible(False)
        parent_layout.addWidget(self.std_datasets_group)
        
        # Initialize dataset list
        self.on_library_changed()
    
    def create_csv_upload_group(self, parent_layout):
        """Create CSV upload controls"""
        self.csv_group = QGroupBox("CSV Upload")
        csv_layout = QVBoxLayout()
        
        # File selection
        self.file_path_label = QLabel("No file selected")
        self.file_path_label.setStyleSheet("padding: 5px; border: 1px solid #ddd; border-radius: 3px; background-color: #000000;")#black
        csv_layout.addWidget(self.file_path_label)
        
        self.browse_btn = QPushButton("Browse CSV File")
        self.browse_btn.clicked.connect(self.browse_csv_file)
        csv_layout.addWidget(self.browse_btn)
        
        # CSV parsing options
        options_group = QGroupBox("Parsing Options")
        options_layout = QGridLayout()
        
        options_layout.addWidget(QLabel("Separator:"), 0, 0)
        self.separator_combo = QComboBox()
        self.separator_combo.addItems([",", ";", "\\t", "|"])
        options_layout.addWidget(self.separator_combo, 0, 1)
        
        options_layout.addWidget(QLabel("Encoding:"), 1, 0)
        self.encoding_combo = QComboBox()
        self.encoding_combo.addItems(["utf-8", "latin-1", "cp1252"])
        options_layout.addWidget(self.encoding_combo, 1, 1)
        
        self.has_header_cb = QCheckBox("Has header row")
        self.has_header_cb.setChecked(True)
        options_layout.addWidget(self.has_header_cb, 2, 0, 1, 2)
        
        options_group.setLayout(options_layout)
        # csv_layout.addWidget(options_group)
        
        # Load button
        self.load_csv_btn = QPushButton("Load CSV")
        self.load_csv_btn.clicked.connect(self.load_csv_file)
        self.load_csv_btn.setEnabled(False)
        self.load_csv_btn.setStyleSheet("""
            QPushButton {
                background-color: #2196F3;
                color: white;
                border: none;
                padding: 8px 16px;
                border-radius: 4px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #1976D2;
            }
            QPushButton:disabled {
                background-color: #cccccc;
            }
        """)
        csv_layout.addWidget(self.load_csv_btn)
        
        self.csv_group.setLayout(csv_layout)
        self.csv_group.setVisible(False)
        parent_layout.addWidget(self.csv_group)
    
    def on_source_changed(self):
        """Handle data source selection change"""
        source = self.source_combo.currentText()
        
        self.std_datasets_group.setVisible(source == "Standard Library Datasets")
        self.csv_group.setVisible(source == "Upload CSV File")
    
    def on_library_changed(self):
        """Handle library selection change"""
        library = self.library_combo.currentText()
        
        self.dataset_combo.clear()
        
        if library == "Scikit-learn":
            datasets_list = DatasetLoader.get_available_datasets(DatasetSource.SKLEARN)
        else:  # Seaborn
            datasets_list = DatasetLoader.get_available_datasets(DatasetSource.SEABORN)
        
        self.dataset_combo.addItems(["Choose dataset"] + datasets_list)
    
    def load_standard_dataset(self):
        """Load selected standard dataset"""
        dataset_name = self.dataset_combo.currentText()
        
        if dataset_name == "Choose dataset":
            QMessageBox.warning(self, "Warning", "Please select a dataset first.")
            return
        
        library = self.library_combo.currentText()
        source = DatasetSource.SKLEARN if library == "Scikit-learn" else DatasetSource.SEABORN
        
        self.start_loading_operation(
            DatasetLoader.load_standard_dataset,
            dataset_name, source
        )
    
    def browse_csv_file(self):
        """Browse for CSV file"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select CSV File", "", "CSV Files (*.csv);;All Files (*)"
        )
        
        if file_path:
            self.csv_file_path = file_path
            file_name = file_path.split('/')[-1]
            self.file_path_label.setText(f"Selected: {file_name}")
            self.load_csv_btn.setEnabled(True)
    
    def load_csv_file(self):
        """Load CSV file"""
        if not self.csv_file_path:
            QMessageBox.warning(self, "Warning", "Please select a CSV file first.")
            return
        
        separator = self.separator_combo.currentText()
        encoding = self.encoding_combo.currentText()
        has_header = self.has_header_cb.isChecked()
        
        self.start_loading_operation(
            DatasetLoader.load_csv_file,
            self.csv_file_path, separator, encoding, has_header
        )
    
    def start_loading_operation(self, loader_func, *args, **kwargs):
        """Start a data loading operation in a separate thread"""
        if self.loading_thread and self.loading_thread.isRunning():
            return  # Already loading
        
        self.loading_started.emit()
        self.set_loading_state(True)
        
        self.loading_thread = DataLoadingThread(loader_func, *args, **kwargs)
        self.loading_thread.data_loaded.connect(self.on_data_loaded)
        self.loading_thread.error_occurred.connect(self.on_loading_error)
        self.loading_thread.finished.connect(self.on_loading_finished)
        self.loading_thread.start()
    
    def on_data_loaded(self, df: pd.DataFrame, description: str):
        """Handle successful data loading"""
        self.dataset_loaded.emit(df, description)
    
    def on_loading_error(self, error_message: str):
        """Handle loading error"""
        QMessageBox.critical(self, "Error", f"Failed to load dataset:\n{error_message}")
    
    def on_loading_finished(self):
        """Handle loading completion"""
        self.set_loading_state(False)
        self.loading_finished.emit()
    
    def set_loading_state(self, is_loading: bool):
        """Set the loading state of the UI"""
        self.load_std_btn.setEnabled(not is_loading)
        self.load_csv_btn.setEnabled(not is_loading and bool(self.csv_file_path))
        
        if is_loading:
            self.load_std_btn.setText("Loading...")
            self.load_csv_btn.setText("Loading...")
        else:
            self.load_std_btn.setText("Load Dataset")
            self.load_csv_btn.setText("Load CSV")


class MainWindow(QMainWindow):
    """Main application window"""
    
    def __init__(self):
        super().__init__()
        self.current_dataset = None
        self.current_dataset_name = None
        self.init_ui()
        self.setup_menu_bar()
        self.setup_status_bar()
        
    def init_ui(self):
        """Initialize the user interface"""
        self.setWindowTitle("MTP-1")
        self.setGeometry(100, 100, 1400, 900)
        
        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main layout
        main_layout = QHBoxLayout()
        
        # Create splitter for resizable panels
        splitter = QSplitter(Qt.Orientation.Horizontal)
        
        # Left panel - Dataset loading
        self.loading_panel = DatasetLoadingPanel()
        self.loading_panel.dataset_loaded.connect(self.on_dataset_loaded)
        self.loading_panel.loading_started.connect(self.on_loading_started)
        self.loading_panel.loading_finished.connect(self.on_loading_finished)
        self.loading_panel.setMaximumWidth(350)
        splitter.addWidget(self.loading_panel)
        
        # Right panel - Data display
        right_panel = self.create_right_panel()
        splitter.addWidget(right_panel)
        
        # Set splitter proportions
        splitter.setSizes([350, 1050])
        
        main_layout.addWidget(splitter)
        central_widget.setLayout(main_layout)
    
    def create_right_panel(self):
        """Create the right panel for data display"""
        panel = QWidget()
        layout = QVBoxLayout()
        
        # Dataset name label
        self.dataset_name_label = QLabel("No dataset loaded")
        self.dataset_name_label.setFont(QFont("Arial", 14, QFont.Weight.Bold))
        self.dataset_name_label.setStyleSheet("padding: 10px; background-color: #000000; border-radius: 5px;")
        layout.addWidget(self.dataset_name_label)
        
        # Create vertical splitter for info and preview
        data_splitter = QSplitter(Qt.Orientation.Vertical)
        
        # Dataset info widget (tabbed)
        self.info_widget = DataInfoTabWidget()
        # data_splitter.addWidget(self.info_widget)
        
        # Data preview widget
        self.preview_widget = DataPreviewWidget()
        data_splitter.addWidget(self.preview_widget)
        
        # Set splitter proportions
        data_splitter.setSizes([400, 450])
        
        layout.addWidget(data_splitter)
        panel.setLayout(layout)
        
        return panel
    
    def setup_menu_bar(self):
        """Setup the menu bar"""
        menubar = self.menuBar()
        
        # File menu
        file_menu = menubar.addMenu('File')
        
        # Export action
        export_action = QAction('Export Data...', self)
        export_action.setShortcut('Ctrl+E')
        export_action.triggered.connect(self.export_data)
        export_action.setEnabled(False)
        file_menu.addAction(export_action)
        self.export_action = export_action
        
        file_menu.addSeparator()
        
        # Exit action
        exit_action = QAction('Exit', self)
        exit_action.setShortcut('Ctrl+Q')
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)
        
        # Help menu
        help_menu = menubar.addMenu('Help')
        
        about_action = QAction('About', self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)
    
    def setup_status_bar(self):
        """Setup the status bar"""
        self.status_bar = self.statusBar()
        self.status_bar.showMessage("Ready - Select a dataset to begin")
    
    def on_dataset_loaded(self, df: pd.DataFrame, description: str):
        """Handle successful dataset loading"""
        self.current_dataset = df
        self.current_dataset_name = description
        self.update_display()
        self.export_action.setEnabled(True)
        self.status_bar.showMessage(f"Successfully loaded: {description}")
    
    def on_loading_started(self):
        """Handle loading start"""
        self.status_bar.showMessage("Loading dataset...")
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
    
    def on_loading_finished(self):
        """Handle loading completion"""
        QApplication.restoreOverrideCursor()
    
    def update_display(self):
        """Update the display with current dataset"""
        if self.current_dataset is not None:
            self.dataset_name_label.setText(self.current_dataset_name)
            self.info_widget.update_all_info(self.current_dataset, self.current_dataset_name)
            self.preview_widget.update_data(self.current_dataset)
        else:
            self.dataset_name_label.setText("No dataset loaded")
            self.info_widget.clear_all_info()
            self.preview_widget.update_data(None)
    
    def export_data(self):
        """Export current dataset"""
        if self.current_dataset is None:
            QMessageBox.warning(self, "Warning", "No dataset loaded to export.")
            return
        
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Export Dataset", "", "CSV Files (*.csv);;Excel Files (*.xlsx);;All Files (*)"
        )
        
        if file_path:
            try:
                if file_path.endswith('.xlsx'):
                    self.current_dataset.to_excel(file_path, index=False)
                else:
                    self.current_dataset.to_csv(file_path, index=False)
                
                QMessageBox.information(self, "Success", f"Dataset exported successfully to:\n{file_path}")
                self.status_bar.showMessage(f"Dataset exported to {file_path}")
                
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to export dataset:\n{str(e)}")
    
    def show_about(self):
        """Show about dialog"""
        QMessageBox.about(self, "About MTP Data Analysis", 
                         "MTP Data Analysis Application\n\n"
                         "A professional desktop application for loading, "
                         "analyzing, and visualizing datasets.\n\n"
                         "Built with PyQt6 and pandas.")
    
    def closeEvent(self, event):
        """Handle application close"""
        # Clean up any running threads
        if hasattr(self.loading_panel, 'loading_thread') and self.loading_panel.loading_thread:
            if self.loading_panel.loading_thread.isRunning():
                self.loading_panel.loading_thread.quit()
                self.loading_panel.loading_thread.wait()
        
        event.accept() 