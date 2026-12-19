"""
Application entry point.
"""
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont

import sys


def setup_application() -> QApplication:
    """Setup and configure the QApplication."""
    # Enable high DPI scaling
    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    
    app = QApplication(sys.argv)
    
    # App metadata
    app.setApplicationName("Image Annotator")
    app.setApplicationVersion("1.0.0")
    app.setOrganizationName("ImageAnnotator")
    
    # Set default font
    font = QFont("Segoe UI", 10)
    app.setFont(font)

    # Dark by default; View → Dark Mode switches (and remembers) the theme
    apply_theme(app, dark=True)

    return app


def apply_theme(app: QApplication, dark: bool):
    """Fusion style with the dark palette, or Fusion's standard light palette."""
    app.setStyle("Fusion")
    app.setPalette(dark_palette() if dark else app.style().standardPalette())


def dark_palette():
    from PySide6.QtGui import QPalette, QColor
    palette = QPalette()

    # Base colors
    palette.setColor(QPalette.Window, QColor(53, 53, 53))
    palette.setColor(QPalette.WindowText, QColor(255, 255, 255))
    palette.setColor(QPalette.Base, QColor(35, 35, 35))
    palette.setColor(QPalette.AlternateBase, QColor(53, 53, 53))
    palette.setColor(QPalette.ToolTipBase, QColor(25, 25, 25))
    palette.setColor(QPalette.ToolTipText, QColor(255, 255, 255))
    palette.setColor(QPalette.Text, QColor(255, 255, 255))
    palette.setColor(QPalette.Button, QColor(53, 53, 53))
    palette.setColor(QPalette.ButtonText, QColor(255, 255, 255))
    palette.setColor(QPalette.BrightText, QColor(255, 0, 0))
    palette.setColor(QPalette.Link, QColor(42, 130, 218))
    palette.setColor(QPalette.Highlight, QColor(42, 130, 218))
    palette.setColor(QPalette.HighlightedText, QColor(35, 35, 35))
    
    # Disabled colors
    palette.setColor(QPalette.Disabled, QPalette.WindowText, QColor(127, 127, 127))
    palette.setColor(QPalette.Disabled, QPalette.Text, QColor(127, 127, 127))
    palette.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(127, 127, 127))
    palette.setColor(QPalette.Disabled, QPalette.Highlight, QColor(80, 80, 80))
    palette.setColor(QPalette.Disabled, QPalette.HighlightedText, QColor(127, 127, 127))
    palette.setColor(QPalette.PlaceholderText, QColor(140, 140, 140))

    return palette


def setup_logging():
    """
    Log to the console and to a rotating file in the app's data folder
    (Windows: %APPDATA%/ImageAnnotator/Image Annotator/logs/annotator.log).
    Set ANNOTATOR_LOG_LEVEL=DEBUG for detailed tool/import messages.
    """
    import logging
    import os
    from logging.handlers import RotatingFileHandler
    from pathlib import Path
    from PySide6.QtCore import QStandardPaths

    level = getattr(logging, os.environ.get("ANNOTATOR_LOG_LEVEL", "INFO").upper(), logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S")
    root = logging.getLogger()
    root.setLevel(level)
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    root.addHandler(console)
    try:
        log_dir = Path(QStandardPaths.writableLocation(QStandardPaths.AppDataLocation)) / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(log_dir / "annotator.log", maxBytes=2_000_000,
                                           backupCount=3, encoding="utf-8")
        file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s"))
        root.addHandler(file_handler)
    except OSError:
        pass

    def log_uncaught(exc_type, exc, tb):
        logging.getLogger("uncaught").critical("Unhandled exception", exc_info=(exc_type, exc, tb))
    sys.excepthook = log_uncaught


def main():
    """Main entry point."""
    app = setup_application()
    setup_logging()  # After the app exists: the log folder comes from its name
    
    from . import startup_guard
    # A start that crashed or froze last time: offer to skip the last project / reset settings
    settings = startup_guard.before_window()
    watchdog = startup_guard.FreezeWatchdog(app)  # Logs where it hangs if the window freezes

    from .main_window import MainWindow
    window = MainWindow()
    window.show()
    startup_guard.after_window_shown(settings)
    # Asks whether to reopen the last project, once the window is on screen
    from PySide6.QtCore import QTimer
    QTimer.singleShot(0, window.offer_last_project)

    code = app.exec()
    watchdog.stop()
    startup_guard.mark_started(settings)  # Closed normally, even within the first seconds
    sys.exit(code)


if __name__ == "__main__":
    main()
