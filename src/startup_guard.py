"""
Recovery from a start that crashed or froze, and a freeze watchdog.

A flag is written to the settings before the window restores the last
project and layout, and cleared once the event loop has run for a few
seconds (or the app exits normally). If the flag is still there at the
next start, that start did not finish: offer to skip the saved project
and layout, or to reset all settings (after backing them up).

Command line:
  --safe-mode       start without reopening the last project or layout
  --reset-settings  back up and clear all settings, then start
"""
import logging
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QObject, QSettings, QStandardPaths, QTimer

log = logging.getLogger(__name__)

ORG, APP = "ImageAnnotator", "ImageAnnotator"  # Same as MainWindow's QSettings
STARTING_KEY = "startup/inProgress"
# What a start restores that can make it hang or crash: the window layout and the last project
SESSION_KEYS = ("lastProject", "geometry", "windowState")
STARTED_OK_AFTER_MS = 5000
FREEZE_SECONDS = 20.0


def app_settings() -> QSettings:
    return QSettings(ORG, APP)


def backup_dir() -> Path:
    return Path(QStandardPaths.writableLocation(QStandardPaths.AppDataLocation)) / "settings-backups"


def backup_settings(settings: QSettings) -> Optional[Path]:
    """Copy every setting into a timestamped .ini file; returns its path (None if it failed)."""
    try:
        folder = backup_dir()
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"settings-{datetime.now():%Y%m%d-%H%M%S}.ini"
        backup = QSettings(str(path), QSettings.IniFormat)
        for key in settings.allKeys():
            backup.setValue(key, settings.value(key))
        backup.sync()
        return path
    except Exception as e:
        log.warning("Could not back up settings: %s", e)
        return None


def restore_settings_backup(path: str, settings: Optional[QSettings] = None):
    """Put a backup made by backup_settings back (replaces the current settings)."""
    settings = settings or app_settings()
    backup = QSettings(str(path), QSettings.IniFormat)
    settings.clear()
    for key in backup.allKeys():
        settings.setValue(key, backup.value(key))
    settings.sync()


def reset_settings(settings: QSettings) -> Optional[Path]:
    path = backup_settings(settings)
    settings.clear()
    settings.sync()
    log.warning("Settings reset (backup: %s)", path)
    return path


def skip_session(settings: QSettings):
    """Forget the last project and window layout; everything else is kept."""
    for key in SESSION_KEYS:
        settings.remove(key)
    settings.sync()
    log.warning("Starting without the last project and window layout")


def _ask_recovery(settings: QSettings) -> str:
    """'skip', 'reset' or 'retry'."""
    from PySide6.QtWidgets import QMessageBox

    project = settings.value("lastProject") or ""
    box = QMessageBox()
    box.setIcon(QMessageBox.Warning)
    box.setWindowTitle("Image Annotator")
    box.setText("The app did not start properly last time (it crashed, froze or was closed while starting).")
    box.setInformativeText(
        "Start without reopening the last project and window layout?"
        + (f"\n\nLast project:\n{project}" if project else "")
        + "\n\nReset All Settings backs them up first, then starts with defaults.")
    skip = box.addButton("Start Without Last Project", QMessageBox.AcceptRole)
    reset = box.addButton("Reset All Settings", QMessageBox.DestructiveRole)
    box.addButton("Try Again Normally", QMessageBox.RejectRole)
    box.setDefaultButton(skip)
    box.exec()
    clicked = box.clickedButton()
    return "skip" if clicked is skip else "reset" if clicked is reset else "retry"


def before_window(argv=None) -> QSettings:
    """
    Call after the QApplication exists and before MainWindow is built:
    handles the command-line flags and a previous start that did not finish,
    then marks this start as in progress.
    """
    argv = sys.argv if argv is None else argv
    settings = app_settings()
    if "--reset-settings" in argv:
        path = reset_settings(settings)
        print(f"Settings reset. Backup: {path}")
    elif "--safe-mode" in argv:
        skip_session(settings)
    elif settings.value(STARTING_KEY, False, type=bool):
        log.warning("The previous start did not finish")
        choice = _ask_recovery(settings)
        if choice == "skip":
            skip_session(settings)
        elif choice == "reset":
            reset_settings(settings)
    settings.setValue(STARTING_KEY, True)
    settings.sync()
    return settings


def mark_started(settings: Optional[QSettings] = None):
    """This start finished (the event loop ran, or the app exited normally)."""
    settings = settings or app_settings()
    settings.remove(STARTING_KEY)
    settings.sync()


def after_window_shown(settings: QSettings):
    """Clear the flag once the event loop has been running for a few seconds."""
    QTimer.singleShot(STARTED_OK_AFTER_MS, lambda: mark_started(settings))


class FreezeWatchdog(QObject):
    """
    Logs where the GUI thread is stuck when it stops responding for
    FREEZE_SECONDS, so a freeze leaves a trace in the log file. Logs once
    per freeze, and again when the app responds again.
    """

    def __init__(self, parent=None, timeout: float = FREEZE_SECONDS):
        super().__init__(parent)
        self._timeout = timeout
        self._last_beat = time.monotonic()
        self._main_id = threading.main_thread().ident
        self._reported = False
        self._stop = threading.Event()
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._beat)
        self._timer.start(1000)
        self._thread = threading.Thread(target=self._watch, name="FreezeWatchdog", daemon=True)
        self._thread.start()

    def _beat(self):
        now = time.monotonic()
        if self._reported:
            log.warning("The app is responding again after %.0f s", now - self._last_beat)
            self._reported = False
        self._last_beat = now

    def _watch(self):
        while not self._stop.wait(2.0):
            stalled = time.monotonic() - self._last_beat
            if stalled >= self._timeout and not self._reported:
                self._reported = True
                frame = sys._current_frames().get(self._main_id)
                stack = "".join(traceback.format_stack(frame)) if frame else "(no stack)"
                log.error("The app has not responded for %.0f s. The main thread is at:\n%s",
                          stalled, stack)

    def stop(self):
        self._stop.set()
        self._timer.stop()
