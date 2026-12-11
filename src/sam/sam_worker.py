"""
Background worker for SAM inference.
"""
from PySide6.QtCore import QObject, Signal, QRunnable, QThreadPool, QMutex
from typing import List, Tuple, Optional
from dataclasses import dataclass, field


@dataclass
class SamRequest:
    """Request for SAM inference."""
    request_id: int
    image_path: str
    positive_points: List[Tuple[float, float]]
    negative_points: List[Tuple[float, float]]
    box: Optional[Tuple[float, float, float, float]]


@dataclass
class SamResult:
    """Result from SAM inference."""
    request_id: int
    success: bool
    polygons: List[List[Tuple[float, float]]]  # List of polygon candidates
    scores: List[float]
    error: str = ""
    pixel_areas: List[int] = field(default_factory=list)  # Mask pixels per polygon


class SamWorkerSignals(QObject):
    """Signals for SAM worker."""
    started = Signal(int)  # request_id
    finished = Signal(object)  # SamResult
    progress = Signal(int, str)  # request_id, message
    error = Signal(int, str)  # request_id, error message
    done = Signal(int)  # request_id; always emitted last, also when cancelled


class SamWorker(QRunnable):
    """
    Background worker for SAM inference.
    Runs in QThreadPool to avoid blocking UI.
    """
    
    def __init__(self, sam_service, request: SamRequest):
        super().__init__()
        self.sam_service = sam_service
        self.request = request
        self.signals = SamWorkerSignals()
        self._cancelled = False
        # Prevent Qt from auto-deleting this runnable while signals are pending
        self.setAutoDelete(False)
    
    def run(self):
        """Execute SAM inference."""
        request_id = self.request.request_id
        try:
            self.signals.started.emit(request_id)
            if self._cancelled:
                return
            # One request at a time on this model: set_image() and predict() must see the same image
            with self.sam_service.request_lock:
                self._run_locked(request_id)
        except Exception as e:
            self.signals.error.emit(request_id, str(e))
        finally:
            self.signals.done.emit(request_id)

    def _run_locked(self, request_id: int):
        if self._cancelled:
            return

        # Set image if needed
        self.signals.progress.emit(request_id, "Loading image embedding...")
        if not self.sam_service.set_image(self.request.image_path):
            self.signals.error.emit(request_id, "Failed to load image")
            return

        if self._cancelled:
            return

        # Run prediction
        self.signals.progress.emit(request_id, "Running SAM prediction...")
        results = self.sam_service.predict(
            positive_points=self.request.positive_points,
            negative_points=self.request.negative_points,
            box=self.request.box,
        )

        if self._cancelled:
            return

        if not results:
            self.signals.finished.emit(SamResult(
                request_id=request_id,
                success=False,
                polygons=[],
                scores=[],
                error="No masks generated"
            ))
            return

        # Convert masks to polygons
        self.signals.progress.emit(request_id, "Converting masks to polygons...")
        all_polygons = []
        all_scores = []
        all_pixel_areas = []

        for mask, score in results:
            if self._cancelled:
                return

            polygons = self.sam_service.mask_to_polygons_with_area(mask)
            if polygons:
                # Take the largest polygon from each mask
                largest, pixels = max(polygons, key=lambda p: self._polygon_area(p[0]))
                all_polygons.append(largest)
                all_scores.append(score)
                all_pixel_areas.append(pixels)

        self.signals.finished.emit(SamResult(
            request_id=request_id,
            success=True,
            polygons=all_polygons,
            scores=all_scores,
            pixel_areas=all_pixel_areas,
        ))
    
    def cancel(self):
        """Cancel the worker."""
        self._cancelled = True
    
    @staticmethod
    def _polygon_area(points: List[Tuple[float, float]]) -> float:
        """Calculate polygon area using shoelace formula."""
        n = len(points)
        if n < 3:
            return 0
        area = 0
        for i in range(n):
            j = (i + 1) % n
            area += points[i][0] * points[j][1]
            area -= points[j][0] * points[i][1]
        return abs(area) / 2

class SamInferenceManager(QObject):
    """
    Manages SAM inference requests with debouncing and cancellation.
    """
    
    result_ready = Signal(object)  # SamResult
    status_changed = Signal(str)  # status message
    
    def __init__(self, sam_service, parent=None):
        super().__init__(parent)
        self.sam_service = sam_service
        self._thread_pool = QThreadPool.globalInstance()
        self._current_request_id = 0
        self._active_worker: Optional[SamWorker] = None
        self._pending_workers: List[SamWorker] = []  # Keep workers alive until done
        self._mutex = QMutex()
    
    def request_inference(self, 
                         image_path: str,
                         positive_points: List[Tuple[float, float]],
                         negative_points: List[Tuple[float, float]] = None,
                         box: Optional[Tuple[float, float, float, float]] = None):
        """
        Request SAM inference. Cancels any pending request.
        """
        self._mutex.lock()
        
        # Cancel active worker (but keep it in pending list until it finishes)
        if self._active_worker:
            self._active_worker.cancel()
        
        # Create new request
        self._current_request_id += 1
        request = SamRequest(
            request_id=self._current_request_id,
            image_path=image_path,
            positive_points=positive_points,
            negative_points=negative_points or [],
            box=box,
        )
        
        # Create and start worker
        worker = SamWorker(self.sam_service, request)
        # Use QueuedConnection for thread safety
        from PySide6.QtCore import Qt
        worker.signals.started.connect(self._on_started, Qt.QueuedConnection)
        worker.signals.finished.connect(self._on_finished, Qt.QueuedConnection)
        worker.signals.progress.connect(self._on_progress, Qt.QueuedConnection)
        worker.signals.error.connect(self._on_error, Qt.QueuedConnection)
        worker.signals.done.connect(self._on_done, Qt.QueuedConnection)
        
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
        self._mutex.unlock()
    
    def _cleanup_worker(self, worker: SamWorker):
        """Remove worker from pending list after it's done."""
        if worker in self._pending_workers:
            self._pending_workers.remove(worker)
    
    def _on_done(self, request_id: int):
        """Every worker ends here (finished, failed or cancelled): release it."""
        for worker in self._pending_workers[:]:
            if worker.request.request_id == request_id:
                self._cleanup_worker(worker)
                break

    def _on_started(self, request_id: int):
        if request_id == self._current_request_id:
            self.status_changed.emit("SAM: Processing...")
    
    def _on_finished(self, result: SamResult):
        # Find and cleanup the worker that finished
        for worker in self._pending_workers[:]:
            if worker.request.request_id == result.request_id:
                self._cleanup_worker(worker)
                break
        
        if result.request_id == self._current_request_id:
            self._active_worker = None
            if result.success:
                self.status_changed.emit(f"SAM: {len(result.polygons)} candidates")
            else:
                self.status_changed.emit(f"SAM: {result.error}")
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
            self.status_changed.emit(f"SAM Error: {error}")
