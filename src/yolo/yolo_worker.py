"""
Background worker for YOLO inference.
"""
from PySide6.QtCore import QObject, Signal, QRunnable, QThreadPool, QMutex
from typing import List, Optional
from dataclasses import dataclass

from .yolo_service import YoloService, YoloResult, YoloSettings


@dataclass
class YoloRequest:
    """Request for YOLO inference."""
    request_id: int
    image_path: str


@dataclass
class YoloInferenceResult:
    """Result from YOLO inference with request tracking."""
    request_id: int
    success: bool
    result: Optional[YoloResult] = None
    error: str = ""


class YoloWorkerSignals(QObject):
    """Signals for YOLO worker."""
    started = Signal(int)  # request_id
    finished = Signal(object)  # YoloInferenceResult
    progress = Signal(int, str)  # request_id, message
    error = Signal(int, str)  # request_id, error message


class YoloWorker(QRunnable):
    """
    Background worker for YOLO inference.
    Runs in QThreadPool to avoid blocking UI.
    """
    
    def __init__(self, yolo_service: YoloService, request: YoloRequest):
        super().__init__()
        self.yolo_service = yolo_service
        self.request = request
        self.signals = YoloWorkerSignals()
        self._cancelled = False
        # Prevent Qt from auto-deleting this runnable while signals are pending
        self.setAutoDelete(False)
    
    def run(self):
        """Execute YOLO inference."""
        request_id = self.request.request_id
        
        try:
            self.signals.started.emit(request_id)
            
            if self._cancelled:
                return
            
            # Check model loaded
            if not self.yolo_service.is_loaded:
                self.signals.progress.emit(request_id, "Loading YOLO model...")
                if not self.yolo_service.load_model():
                    self.signals.error.emit(request_id, "Failed to load model")
                    return
            
            if self._cancelled:
                return
            
            # Run prediction
            self.signals.progress.emit(request_id, "Running YOLO prediction...")
            result = self.yolo_service.predict(self.request.image_path)
            
            if self._cancelled:
                return
            
            if result is None:
                self.signals.finished.emit(YoloInferenceResult(
                    request_id=request_id,
                    success=False,
                    error="No predictions returned"
                ))
                return
            
            self.signals.finished.emit(YoloInferenceResult(
                request_id=request_id,
                success=True,
                result=result,
            ))
            
        except Exception as e:
            self.signals.error.emit(request_id, str(e))
    
    def cancel(self):
        """Cancel the worker."""
        self._cancelled = True


class YoloInferenceManager(QObject):
    """
    Manages YOLO inference requests with cancellation support.
    """
    
    result_ready = Signal(object)  # YoloInferenceResult
    status_changed = Signal(str)  # status message
    prediction_started = Signal()
    prediction_finished = Signal()
    
    def __init__(self, yolo_service: YoloService, parent=None):
        super().__init__(parent)
        self.yolo_service = yolo_service
        self._thread_pool = QThreadPool.globalInstance()
        self._current_request_id = 0
        self._active_worker: Optional[YoloWorker] = None
        self._pending_workers: List[YoloWorker] = []  # Keep workers alive until done
        self._mutex = QMutex()
    
    def request_inference(self, image_path: str):
        """
        Request YOLO inference. Cancels any pending request.
        """
        self._mutex.lock()
        
        # Cancel active worker (but keep it in pending list until it finishes)
        if self._active_worker:
            self._active_worker.cancel()
        
        # Create new request
        self._current_request_id += 1
        request = YoloRequest(
            request_id=self._current_request_id,
            image_path=image_path,
        )
        
        # Create and start worker
        worker = YoloWorker(self.yolo_service, request)
        # Use QueuedConnection for thread safety
        from PySide6.QtCore import Qt
        worker.signals.started.connect(self._on_started, Qt.QueuedConnection)
        worker.signals.finished.connect(self._on_finished, Qt.QueuedConnection)
        worker.signals.progress.connect(self._on_progress, Qt.QueuedConnection)
        worker.signals.error.connect(self._on_error, Qt.QueuedConnection)
        
        self._active_worker = worker
        self._pending_workers.append(worker)  # Keep reference to prevent GC
        self._thread_pool.start(worker)
        
        self._mutex.unlock()
    
    def cancel_current(self):
        """Cancel current inference."""
        self._mutex.lock()
        if self._active_worker:
            self._active_worker.cancel()
            self._active_worker = None
            self.status_changed.emit("Prediction cancelled")
        self._mutex.unlock()
    
    def _cleanup_worker(self, worker: YoloWorker):
        """Remove worker from pending list after it's done."""
        if worker in self._pending_workers:
            self._pending_workers.remove(worker)
    
    def _on_started(self, request_id: int):
        if request_id == self._current_request_id:
            self.prediction_started.emit()
            self.status_changed.emit("YOLO: Processing...")
    
    def _on_finished(self, result: YoloInferenceResult):
        # Find and cleanup the worker that finished
        for worker in self._pending_workers[:]:
            if worker.request.request_id == result.request_id:
                self._cleanup_worker(worker)
                break
        
        if result.request_id == self._current_request_id:
            self._active_worker = None
            self.prediction_finished.emit()
            if result.success and result.result:
                count = len(result.result.predictions)
                self.status_changed.emit(f"YOLO: {count} predictions")
            else:
                self.status_changed.emit(f"YOLO: {result.error}")
            self.result_ready.emit(result)
    
    def _on_progress(self, request_id: int, message: str):
        if request_id == self._current_request_id:
            self.status_changed.emit(message)
    
    def _on_error(self, request_id: int, error: str):
        # Find and cleanup the worker that errored
        for worker in self._pending_workers[:]:
            if worker.request.request_id == request_id:
                self._cleanup_worker(worker)
                break
        
        if request_id == self._current_request_id:
            self._active_worker = None
            self.prediction_finished.emit()
            self.status_changed.emit(f"YOLO Error: {error}")


class BatchYoloWorker(QRunnable):
    """
    Worker for batch YOLO inference across multiple images.
    """
    
    def __init__(self, yolo_service: YoloService, image_paths: List[str], auto_accept: bool = False):
        super().__init__()
        self.yolo_service = yolo_service
        self.image_paths = image_paths
        self.auto_accept = auto_accept
        self.signals = BatchYoloSignals()
        self._cancelled = False
        # Prevent Qt from auto-deleting this runnable while signals are pending
        self.setAutoDelete(False)
    
    def run(self):
        """Process all images."""
        total = len(self.image_paths)
        
        for i, image_path in enumerate(self.image_paths):
            if self._cancelled:
                self.signals.cancelled.emit()
                return
            
            self.signals.progress.emit(i + 1, total, image_path)
            
            try:
                result = self.yolo_service.predict(image_path)
                if result:
                    self.signals.image_completed.emit(image_path, result, self.auto_accept)
            except Exception as e:
                self.signals.error.emit(image_path, str(e))
        
        self.signals.finished.emit()
    
    def cancel(self):
        self._cancelled = True


class BatchYoloSignals(QObject):
    """Signals for batch YOLO worker."""
    progress = Signal(int, int, str)  # current, total, image_path
    image_completed = Signal(str, object, bool)  # image_path, YoloResult, auto_accept
    error = Signal(str, str)  # image_path, error
    finished = Signal()
    cancelled = Signal()
