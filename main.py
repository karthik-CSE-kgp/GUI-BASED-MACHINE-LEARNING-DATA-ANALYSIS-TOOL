#!/usr/bin/env python3
"""
MTP Data Analysis Application

Main entry point for the desktop GUI application.
Professional modular structure with proper error handling and logging.
"""

import sys
import logging
import traceback
from pathlib import Path
from PyQt6.QtWidgets import QApplication, QMessageBox
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QIcon

# Add src directory to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.gui.main_window import MainWindow


def setup_logging():
    """
    Set up application-wide logging.

    This function performs the following steps:
    1. Ensures a 'logs' directory exists in the same directory as this script.
    2. Configures the Python logging system to:
        - Log messages at INFO level or higher.
        - Use a specific log message format that includes the timestamp, logger name, log level, and message.
        - Output logs both to a file ('logs/app.log') and to the console (stdout).
    3. Sets the logging level for the 'matplotlib' and 'PIL' libraries to WARNING, so that only warnings and errors from these libraries are shown (suppressing less important log messages).

    This setup helps in debugging and monitoring the application by keeping a persistent log file and showing important messages in the console.
    """
    # Create logs directory if it doesn't exist
    logs_dir = Path(__file__).parent / "logs"
    logs_dir.mkdir(exist_ok=True)
    
    # Configure logging to file and console with a specific format
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(logs_dir / "app.log"),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    # Reduce verbosity of third-party libraries
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)


def handle_exception(exc_type, exc_value, exc_traceback):
    """Handle uncaught exceptions"""
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_traceback)
        return
    
    # Log the exception
    logger = logging.getLogger(__name__)
    logger.critical("Uncaught exception", exc_info=(exc_type, exc_value, exc_traceback))
    
    # Show error dialog if GUI is available
    if QApplication.instance():
        error_msg = f"An unexpected error occurred:\n\n{exc_type.__name__}: {exc_value}"
        QMessageBox.critical(None, "Critical Error", error_msg)


def setup_application():
    """Setup the Qt application with proper configuration"""
    # Enable high DPI scaling
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    
    app = QApplication(sys.argv)
    
    # Set application properties
    app.setApplicationName("MTP-1")
    app.setOrganizationName("IITKGP - CSE")
    app.setOrganizationDomain("iitkgp.ac.in")
    
    # Set application style
    app.setStyle("Fusion")
    
    return app


def check_dependencies():
    """Check if all required dependencies are available"""
    required_modules = [
        ('pandas', 'pandas'),
        ('numpy', 'numpy'),
        ('sklearn', 'scikit-learn'),
        ('seaborn', 'seaborn'),
        ('matplotlib', 'matplotlib'),
        ('PyQt6', 'PyQt6')
    ]
    
    missing_modules = []
    
    for module_name, package_name in required_modules:
        try:
            __import__(module_name)
        except ImportError:
            missing_modules.append(package_name)
    
    if missing_modules:
        error_msg = (
            "Missing required dependencies:\n\n" +
            "\n".join(f"• {module}" for module in missing_modules) +
            "\n\nPlease install them using:\n" +
            f"pip install {' '.join(missing_modules)}"
        )
        
        if QApplication.instance():
            QMessageBox.critical(None, "Missing Dependencies", error_msg)
        else:
            print(error_msg)
        
        return False
    
    return True


def main():
    """Main application entry point"""
    try:
        # Setup logging
        setup_logging()
        logger = logging.getLogger(__name__)
        logger.info("Starting")
        
        # Setup exception handling
        sys.excepthook = handle_exception
        
        # Setup Qt application
        app = setup_application()
        
        # Check dependencies
        if not check_dependencies():
            return 1
        
        # Create and show main window
        try:
            main_window = MainWindow()
            main_window.show()
            
            logger.info("Application started successfully")
            
            # Run the application
            exit_code = app.exec()
            logger.info(f"Application exited with code: {exit_code}")
            
            return exit_code
            
        except Exception as e:
            logger.critical(f"Failed to create main window: {e}")
            logger.critical(traceback.format_exc())
            
            QMessageBox.critical(
                None, 
                "Startup Error", 
                f"Failed to start the application:\n\n{str(e)}\n\nCheck the log file for details."
            )
            return 1
    
    except Exception as e:
        # Fallback error handling if logging setup fails
        print(f"Critical startup error: {e}")
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code) 