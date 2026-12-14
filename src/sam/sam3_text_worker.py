"""
Background worker for SAM3 text prompt inference.
"""
from PySide6.QtCore import QObject, Signal, QRunnable, QThreadPool, QMutex
from typing import List, Tuple, Optional
from dataclasses import dataclass, field


@dataclass
class Sam3TextRequest:
    """Request for SAM3 text inference."""
    request_id: int
    image_path: str
    text_prompts: List[str]


@dataclass
class Sam3TextResult:
    """Result from SAM3 text inference."""
    request_id: int
    success: bool
    polygons: List[List[Tuple[float, float]]]  # List of polygon point lists
    labels: List[str]  # Label for each polygon
    error: str = ""
    pixel_areas: List[int] = field(default_factory=list)  # Mask pixels per polygon


class Sam3TextWorkerSignals(QObject):
    """Signals for SAM3 text worker."""
    started = Signal(int)  # request_id
    finished = Signal(object)  # Sam3TextResult
    progress = Signal(int, str)  # request_id, message
    error = Signal(int, str)  # request_id, error message


class Sam3TextWorker(QRunnable):
    """
    Background worker for SAM3 text inference.
    Runs in QThreadPool to avoid blocking UI.
    """
    
    def __init__(self, sam3_service, request: Sam3TextRequest):
        super().__init__()
        self.sam3_service = sam3_service
        self.request = request
        self.signals = Sam3TextWorkerSignals()
        self._cancelled = False
        # Prevent Qt from auto-deleting this runnable while signals are pending
        self.setAutoDelete(False)
    
    def run(self):
        """Execute SAM3 text inference."""
        request_id = self.request.request_id
        
        try:
            self.signals.started.emit(request_id)
            
            if self._cancelled:
                return
            
            if getattr(self.sam3_service.settings, "tile_size", 0) > 0:
                self._run_tiled(request_id)
                return

            # Set image
            self.signals.progress.emit(request_id, "Loading image for SAM3...")
            if not self.sam3_service.set_image(self.request.image_path):
                self.signals.error.emit(request_id, "Failed to load image")
                return
            
            if self._cancelled:
                return
            
            # Run text prediction
            prompts_str = ", ".join(self.request.text_prompts)
            self.signals.progress.emit(request_id, f"Running SAM3: '{prompts_str}'...")
            
            masks, boxes, labels = self.sam3_service.predict_text(self.request.text_prompts)
            
            if self._cancelled:
                return
            
            if masks is None or len(masks) == 0:
                self.signals.finished.emit(Sam3TextResult(
                    request_id=request_id,
                    success=False,
                    polygons=[],
                    labels=[],
                    error="No objects found matching the text prompt"
                ))
                return
            
            # Convert masks to polygons
            self.signals.progress.emit(request_id, "Converting masks to polygons...")
            all_polygons = []
            all_labels = []
            all_pixel_areas = []

            for i, mask in enumerate(masks):
                if self._cancelled:
                    return

                polygons = self.sam3_service.mask_to_polygons_with_area(mask)
                if polygons:
                    # Take the largest polygon from each mask
                    largest, pixels = max(polygons, key=lambda p: self._polygon_area(p[0]))
                    all_polygons.append(largest)
                    all_labels.append(labels[i] if i < len(labels) else labels[-1])
                    all_pixel_areas.append(pixels)

            self.signals.finished.emit(Sam3TextResult(
                request_id=request_id,
                success=True,
                polygons=all_polygons,
                labels=all_labels,
                pixel_areas=all_pixel_areas,
            ))
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.signals.error.emit(request_id, str(e))
    
    def _run_tiled(self, request_id):
        prompts = self.request.text_prompts
        self.signals.progress.emit(request_id, f"Running SAM3 on tiles: '{', '.join(prompts)}'...")
        preds = self.sam3_service.predict_polygons(self.request.image_path, prompts)
        if self._cancelled:
            return
        if not preds:
            self.signals.finished.emit(Sam3TextResult(request_id=request_id, success=False, polygons=[], labels=[],
                                                      error="No objects found matching the text prompt"))
            return
        self.signals.finished.emit(Sam3TextResult(
            request_id=request_id, success=True,
            polygons=[p["points"] for p in preds], labels=[p["class_name"] for p in preds],
            pixel_areas=[p["mask_area"] if p["mask_area"] is not None else int(round(self._polygon_area(p["points"])))
                         for p in preds],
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


class Sam3TextInferenceManager(QObject):
    """
    Manages SAM3 text inference requests with cancellation support.
    """
    
    result_ready = Signal(object)  # Sam3TextResult
    status_changed = Signal(str)  # status message
    
    def __init__(self, sam3_service, parent=None):
        super().__init__(parent)
        self.sam3_service = sam3_service
        self._thread_pool = QThreadPool.globalInstance()
        self._current_request_id = 0
        self._active_worker: Optional[Sam3TextWorker] = None
        self._pending_workers: List[Sam3TextWorker] = []  # Keep workers alive until done
        self._mutex = QMutex()
    
    def request_inference(self, 
                         image_path: str,
                         text_prompts: List[str]):
        """
        Request SAM3 text inference. Cancels any pending request.
        """
        self._mutex.lock()
        
        # Cancel active worker (but keep it in pending list until it finishes)
        if self._active_worker:
            self._active_worker.cancel()
        
        # Create new request
        self._current_request_id += 1
        request = Sam3TextRequest(
            request_id=self._current_request_id,
            image_path=image_path,
            text_prompts=text_prompts,
        )
        
        # Create and start worker
        worker = Sam3TextWorker(self.sam3_service, request)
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
        self._mutex.unlock()
    
    def _cleanup_worker(self, worker: Sam3TextWorker):
        """Remove worker from pending list after it's done."""
        if worker in self._pending_workers:
            self._pending_workers.remove(worker)
    
    def _on_started(self, request_id: int):
        if request_id == self._current_request_id:
            self.status_changed.emit("SAM3: Processing...")
    
    def _on_finished(self, result: Sam3TextResult):
        # Find and cleanup the worker that finished
        for worker in self._pending_workers[:]:
            if worker.request.request_id == result.request_id:
                self._cleanup_worker(worker)
                break
        
        if result.request_id == self._current_request_id:
            self._active_worker = None
            if result.success:
                self.status_changed.emit(f"SAM3: Found {len(result.polygons)} objects")
            else:
                self.status_changed.emit(f"SAM3: {result.error}")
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
            self.status_changed.emit(f"SAM3 Error: {error}")
