"""
Main window for the Image Annotator application.
"""
from PySide6.QtWidgets import (
    QMainWindow, QToolBar, QDockWidget, QStatusBar, QFileDialog,
    QMessageBox, QApplication, QLabel, QWidget, QVBoxLayout, QMenu, QMenuBar,
    QInputDialog, QProgressDialog
)
from PySide6.QtCore import Qt, Signal, Slot, QTimer, QSettings
from PySide6.QtGui import QAction, QKeySequence, QIcon, QUndoStack, QCloseEvent, QPixmapCache

from dataclasses import fields
from pathlib import Path
from typing import Optional

from .canvas import CanvasView, CanvasScene
from .tools import (
    BaseTool, ToolType, SelectTool, PanTool,
    PolygonTool, SmartPolygonTool, BBoxTool, OBBTool, AlignTool, BrushTool, CalibrateTool, KeypointTool
)
from .main_window_features import FeaturesMixin
from .main_window_keypoints import KeypointsMixin
from .widgets import ClassPanel, AnnotationPanel, PropertiesPanel
from .widgets.sam_settings_dialog import SamSettingsDialog
from .widgets.yolo_panel import YoloPanel
from .widgets.data_generator_dialog import DataGeneratorDialog
from .widgets.straighten_dialog import StraightenDialog
from .widgets.split_dialog import SplitDialog
from .models import (
    Project, ImageEntry, PolygonAnnotation, BBoxAnnotation, OBBAnnotation, LabelStatus, AnnotationSource,
    ClassDefinition, KeypointAnnotation, Keypoint,
)
from .io import ProjectIO, YOLOExporter, COCOExporter, SAM2Exporter
from .io.dataset_split import (
    SplitSettings, DEFAULT_RATIOS, export_split, existing_dataset_dirs, ExportCancelled,
)
from .io.image_transform import (
    RotationMode, rotation_geometry, rotate_pixels, read_image, encode_image,
    backup_original, angle_to_nearest_axis, transform_annotations,
)
from .sam import SamService, SamInferenceManager, SamSettings
from .sam import Sam3TextService, Sam3TextSettings, Sam3TextInferenceManager
from .yolo import YoloService, YoloSettings, YoloInferenceManager
from .commands import (
    CreatePolygonCommand, DeletePolygonCommand, CreateBBoxCommand,
    CreateOBBCommand, DeleteOBBCommand,
    AcceptProposalCommand, RejectProposalCommand,
    AcceptAllProposalsCommand, RejectAllProposalsCommand,
    RotateImageCommand,
)


class MainWindow(FeaturesMixin, KeypointsMixin, QMainWindow):
    """
    Main application window.
    """
    
    def __init__(self):
        super().__init__()
        
        self.setWindowTitle("Image Annotator")
        self.setMinimumSize(1200, 800)
        
        # Core state
        self._project: Optional[Project] = None
        self._selected_annotation_id: Optional[str] = None
        self._project_file_path: str = ""
        self._current_tool: Optional[BaseTool] = None
        self._undo_stack = QUndoStack(self)
        self._settings = QSettings("ImageAnnotator", "ImageAnnotator")
        
        # SAM service
        self._sam_settings = SamSettings()
        self._sam_service = SamService(self._sam_settings)
        self._sam_manager: Optional[SamInferenceManager] = None
        
        # YOLO service
        self._yolo_settings = YoloSettings()
        self._yolo_service = YoloService(self._yolo_settings)
        self._yolo_manager: Optional[YoloInferenceManager] = None
        
        # SAM3 text service
        self._sam3_text_settings = Sam3TextSettings()
        self._sam3_text_service = Sam3TextService(self._sam3_text_settings)
        self._sam3_text_manager: Optional[Sam3TextInferenceManager] = None
        self._sam3_text_dialog = None  # Keep dialog reference for result handling

        # SAM3 point/box service: interactive SAM3 model, loaded when its tool is first used
        self._sam3_interactive_service: Optional[SamService] = None
        self._sam3_interactive_manager: Optional[SamInferenceManager] = None

        # Checkpoint paths etc. chosen in SAM Settings survive restarts
        self._restore_sam_settings()

        # Autosave timer
        self._autosave_timer = QTimer(self)
        self._autosave_timer.timeout.connect(self._autosave)
        
        # Setup UI
        self._setup_canvas()
        self._setup_tools()
        self._setup_menus()
        self._setup_toolbar()
        self._setup_dock_widgets()
        self._setup_status_bar()
        self._setup_shortcuts()
        
        # Connect signals
        self._connect_signals()
        self._connect_feature_signals()
        self._connect_keypoint_signals()

        # Restore state
        self._restore_feature_state()
        self._restore_state()
        
        # Set default tool
        self._set_tool(ToolType.SELECT)
    
    def _setup_canvas(self):
        """Setup the central canvas."""
        self._scene = CanvasScene(self)
        self._canvas = CanvasView(self._scene, self)
        self.setCentralWidget(self._canvas)
    
    def _setup_tools(self):
        """Initialize tools."""
        self._tools = {
            ToolType.SELECT: SelectTool(self),
            ToolType.PAN: PanTool(self),
            ToolType.POLYGON: PolygonTool(self),
            ToolType.SMART_POLYGON: SmartPolygonTool(self),
            ToolType.SAM3_INTERACTIVE: SmartPolygonTool(
                self, tool_type=ToolType.SAM3_INTERACTIVE, label="SAM3"
            ),
            ToolType.BBOX: BBoxTool(self),
            ToolType.OBB: OBBTool(self),
            ToolType.ALIGN: AlignTool(self),
            ToolType.BRUSH: BrushTool(self),
            ToolType.CALIBRATE: CalibrateTool(self),
            ToolType.KEYPOINT: KeypointTool(self),
        }
        
        for tool in self._tools.values():
            tool.set_view(self._canvas)
            tool.status_message.connect(self._update_status)
            tool.cursor_changed.connect(self._canvas.setCursor)
        
        # Connect polygon tools
        self._tools[ToolType.POLYGON].polygon_created.connect(self._on_polygon_created)
        self._tools[ToolType.SMART_POLYGON].polygon_created.connect(self._on_polygon_created)
        self._tools[ToolType.SMART_POLYGON].inference_requested.connect(self._on_sam_requested)
        self._tools[ToolType.SAM3_INTERACTIVE].polygon_created.connect(self._on_polygon_created)
        self._tools[ToolType.SAM3_INTERACTIVE].inference_requested.connect(self._on_sam3_interactive_requested)
        self._tools[ToolType.BBOX].bbox_created.connect(self._on_bbox_created)
        self._tools[ToolType.OBB].obb_created.connect(self._on_obb_created)
        self._tools[ToolType.ALIGN].line_drawn.connect(self._on_align_line_drawn)
    
    def _setup_menus(self):
        """Setup menu bar."""
        menubar = self.menuBar()
        
        # File menu
        file_menu = menubar.addMenu("&File")
        
        load_work_action = file_menu.addAction("Load Work...")
        load_work_action.setShortcut(QKeySequence.Open)
        load_work_action.triggered.connect(self._open_project)
        
        open_folder_action = file_menu.addAction("Open Image Folder...")
        open_folder_action.triggered.connect(self._open_folder)
        
        file_menu.addSeparator()
        
        save_action = file_menu.addAction("Save Work")
        save_action.setShortcut(QKeySequence.Save)
        save_action.triggered.connect(self._save_project)
        self._file_menu, self._file_save_action = file_menu, save_action
        
        save_as_action = file_menu.addAction("Save Work As...")
        save_as_action.setShortcut(QKeySequence("Ctrl+Shift+S"))
        save_as_action.triggered.connect(self._save_project_as)
        
        file_menu.addSeparator()
        
        # Export submenu
        export_menu = file_menu.addMenu("Export")
        self._export_menu = export_menu

        export_yolo_det = export_menu.addAction("YOLO Detection...")
        export_yolo_det.triggered.connect(self._export_yolo_detection)
        
        export_yolo_seg = export_menu.addAction("YOLO Segmentation...")
        export_yolo_seg.triggered.connect(self._export_yolo_segmentation)
        
        export_sam2 = export_menu.addAction("SAM 2...")
        export_sam2.triggered.connect(self._export_sam2)
        
        export_yolo_obb = export_menu.addAction("YOLO OBB...")
        export_yolo_obb.triggered.connect(self._export_yolo_obb)
        
        # Import submenu
        import_menu = file_menu.addMenu("Import")
        self._import_menu = import_menu

        import_yolo = import_menu.addAction("YOLO Labels...")
        import_yolo.triggered.connect(self._import_yolo_labels)
        
        import_yolo_obb = import_menu.addAction("YOLO OBB Labels...")
        import_yolo_obb.triggered.connect(self._import_yolo_obb_labels)
        
        import_sam2 = import_menu.addAction("SAM 2 Labels...")
        import_sam2.triggered.connect(self._import_sam2_labels)
        
        file_menu.addSeparator()
        
        exit_action = file_menu.addAction("Exit")
        exit_action.setShortcut(QKeySequence.Quit)
        exit_action.triggered.connect(self.close)
        
        # Edit menu
        edit_menu = menubar.addMenu("&Edit")
        self._edit_menu = edit_menu

        undo_action = self._undo_stack.createUndoAction(self, "Undo")
        undo_action.setShortcut(QKeySequence.Undo)
        edit_menu.addAction(undo_action)
        
        redo_action = self._undo_stack.createRedoAction(self, "Redo")
        redo_action.setShortcuts([QKeySequence.Redo, QKeySequence("Ctrl+Y")])
        edit_menu.addAction(redo_action)
        
        edit_menu.addSeparator()
        
        delete_action = edit_menu.addAction("Delete Selected")
        delete_action.setShortcut(QKeySequence.Delete)
        delete_action.triggered.connect(self._delete_selected)
        
        delete_all_action = edit_menu.addAction("Delete All Annotations")
        delete_all_action.setShortcut("Ctrl+Shift+Delete")
        delete_all_action.triggered.connect(self._delete_all_annotations)
        
        # View menu (dock panel toggles are added in _setup_dock_widgets)
        view_menu = menubar.addMenu("&View")
        self._view_menu = view_menu

        fit_action = view_menu.addAction("Fit in View")
        fit_action.setShortcut("F")
        fit_action.triggered.connect(self._canvas.fit_in_view)
        
        reset_zoom_action = view_menu.addAction("Reset Zoom")
        reset_zoom_action.setShortcut("0")
        reset_zoom_action.triggered.connect(self._canvas.reset_zoom)
        
        zoom_in_action = view_menu.addAction("Zoom In")
        zoom_in_action.setShortcut("+")
        zoom_in_action.triggered.connect(self._canvas.zoom_in)
        
        zoom_out_action = view_menu.addAction("Zoom Out")
        zoom_out_action.setShortcut("-")
        zoom_out_action.triggered.connect(self._canvas.zoom_out)
        
        # Image menu (rotation / straightening)
        image_menu = menubar.addMenu("&Image")
        
        self._rotate_left_action = image_menu.addAction("Rotate Left 90°")
        self._rotate_left_action.setShortcut("Ctrl+L")
        self._rotate_left_action.triggered.connect(lambda: self._rotate_current_image(-90))
        
        self._rotate_right_action = image_menu.addAction("Rotate Right 90°")
        self._rotate_right_action.setShortcut("Ctrl+R")
        self._rotate_right_action.triggered.connect(lambda: self._rotate_current_image(90))
        
        rotate_180_action = image_menu.addAction("Rotate 180°")
        rotate_180_action.triggered.connect(lambda: self._rotate_current_image(180))
        
        image_menu.addSeparator()
        
        straighten_action = image_menu.addAction("Straighten...")
        straighten_action.setShortcut("Ctrl+T")
        straighten_action.triggered.connect(lambda: self._show_straighten_dialog())
        
        align_action = image_menu.addAction("Align to Line")
        align_action.triggered.connect(lambda: self._set_tool(ToolType.ALIGN))
        
        image_menu.addSeparator()
        
        self._grid_action = image_menu.addAction("Show Alignment Grid")
        self._grid_action.setShortcut("Ctrl+G")
        self._grid_action.setCheckable(True)
        self._grid_action.toggled.connect(self._canvas.set_grid_visible)
        
        # Data menu
        data_menu = menubar.addMenu("&Data")
        self._data_menu = data_menu

        data_gen_action = data_menu.addAction("Data Generation...")
        data_gen_action.triggered.connect(self._show_data_generator)

        # Plot menu
        plot_menu = menubar.addMenu("&Plot")
        self._plot_menu = plot_menu

        plot_action = plot_menu.addAction("Plot Labeled Images...")
        plot_action.setShortcut("Ctrl+Shift+P")
        plot_action.triggered.connect(self._show_plot_dialog)

        # SAM menu
        sam_menu = menubar.addMenu("&SAM")
        self._sam_menu = sam_menu

        sam_settings_action = sam_menu.addAction("SAM Settings...")
        sam_settings_action.triggered.connect(self._show_sam_settings)

        # Review, Measure and the other added entries
        self._setup_feature_menus()
        self._setup_keypoint_menus()

    def _setup_toolbar(self):
        """Setup the left toolbar."""
        toolbar = QToolBar("Tools")
        toolbar.setMovable(False)
        toolbar.setOrientation(Qt.Vertical)
        self.addToolBar(Qt.LeftToolBarArea, toolbar)
        
        # Tool buttons
        tools_info = [
            (ToolType.SELECT, "Select", "V"),
            (ToolType.PAN, "Pan", "H"),
            (ToolType.POLYGON, "Polygon", "P"),
            (ToolType.SMART_POLYGON, "Smart (SAM 2)", "S"),
            (ToolType.SAM3_INTERACTIVE, "Smart (SAM 3)", "Shift+S"),
            (ToolType.BBOX, "BBox", "B"),
            (ToolType.OBB, "OBB", "O"),
            (ToolType.KEYPOINT, "Keypoints", "K"),
            (ToolType.ALIGN, "Align", "L"),
            (ToolType.BRUSH, "Brush", "E"),
        ]
        
        self._tool_actions = {}
        for tool_type, name, shortcut in tools_info:
            action = QAction(name, self)
            action.setCheckable(True)
            action.setShortcut(shortcut)
            action.triggered.connect(lambda checked, t=tool_type: self._set_tool(t))
            toolbar.addAction(action)
            self._tool_actions[tool_type] = action

        # Image rotation buttons
        toolbar.addSeparator()
        self._rotate_left_action.setIconText("⟲ 90°")
        self._rotate_right_action.setIconText("⟳ 90°")
        toolbar.addAction(self._rotate_left_action)
        toolbar.addAction(self._rotate_right_action)
    
    def _setup_dock_widgets(self):
        """Setup right dock widgets."""
        # Enable dock nesting so panels can be rearranged freely
        self.setDockNestingEnabled(True)
        
        dock_features = (
            QDockWidget.DockWidgetMovable |
            QDockWidget.DockWidgetFloatable |
            QDockWidget.DockWidgetClosable
        )
        
        # Class panel
        self._class_dock = QDockWidget("Classes", self)
        self._class_dock.setFeatures(dock_features)
        self._class_dock.setAllowedAreas(Qt.AllDockWidgetAreas)
        self._class_panel = ClassPanel()
        self._class_dock.setWidget(self._class_panel)
        self.addDockWidget(Qt.RightDockWidgetArea, self._class_dock)
        
        # Annotation panel
        self._annotation_dock = QDockWidget("Annotations", self)
        self._annotation_dock.setFeatures(dock_features)
        self._annotation_dock.setAllowedAreas(Qt.AllDockWidgetAreas)
        self._annotation_panel = AnnotationPanel()
        self._annotation_dock.setWidget(self._annotation_panel)
        self.addDockWidget(Qt.RightDockWidgetArea, self._annotation_dock)
        
        # Properties panel
        self._properties_dock = QDockWidget("Properties", self)
        self._properties_dock.setFeatures(dock_features)
        self._properties_dock.setAllowedAreas(Qt.AllDockWidgetAreas)
        self._properties_panel = PropertiesPanel()
        self._properties_dock.setWidget(self._properties_panel)
        self.addDockWidget(Qt.RightDockWidgetArea, self._properties_dock)
        
        # YOLO panel
        self._yolo_dock = QDockWidget("YOLO", self)
        self._yolo_dock.setFeatures(dock_features)
        self._yolo_dock.setAllowedAreas(Qt.AllDockWidgetAreas)
        self._yolo_panel = YoloPanel()
        self._yolo_dock.setWidget(self._yolo_panel)
        self.addDockWidget(Qt.RightDockWidgetArea, self._yolo_dock)
        
        # Connect YOLO panel signals
        self._yolo_panel.predict_requested.connect(self._predict_with_yolo)
        self._yolo_panel.accept_all_requested.connect(self._accept_all_proposals)
        self._yolo_panel.reject_all_requested.connect(self._reject_all_proposals)
        self._yolo_panel.settings_changed.connect(self._on_yolo_settings_changed)
        
        # SAM3 panel
        from .widgets.sam3_panel import Sam3Panel
        self._sam3_dock = QDockWidget("SAM3", self)
        self._sam3_dock.setFeatures(dock_features)
        self._sam3_dock.setAllowedAreas(Qt.AllDockWidgetAreas)
        self._sam3_panel = Sam3Panel()
        self._sam3_dock.setWidget(self._sam3_panel)
        self.addDockWidget(Qt.RightDockWidgetArea, self._sam3_dock)
        
        # Connect SAM3 panel signals
        self._sam3_panel.predict_requested.connect(self._on_sam3_panel_predict)
        self._sam3_panel.interactive_tool_requested.connect(
            lambda: self._set_tool(ToolType.SAM3_INTERACTIVE)
        )
        self._sam3_panel.accept_all_requested.connect(self._accept_all_proposals)
        self._sam3_panel.reject_all_requested.connect(self._reject_all_proposals)
        
        # Keypoints of the selected instance
        self._setup_keypoint_dock(dock_features)

        # Stack docks as tabs (Annotations, Properties, Keypoints, YOLO, SAM3)
        self.tabifyDockWidget(self._annotation_dock, self._properties_dock)
        self.tabifyDockWidget(self._properties_dock, self._keypoint_dock)
        self.tabifyDockWidget(self._keypoint_dock, self._yolo_dock)
        self.tabifyDockWidget(self._yolo_dock, self._sam3_dock)
        self._annotation_dock.raise_()
        
        # Dock visibility toggles go in the existing View menu
        view_menu = self._view_menu
        view_menu.addSeparator()
        view_menu.addAction(self._class_dock.toggleViewAction())
        view_menu.addAction(self._annotation_dock.toggleViewAction())
        view_menu.addAction(self._properties_dock.toggleViewAction())
        view_menu.addAction(self._keypoint_dock.toggleViewAction())
        view_menu.addAction(self._yolo_dock.toggleViewAction())
        view_menu.addAction(self._sam3_dock.toggleViewAction())

        # Images list with review status (left side)
        self._setup_images_dock(dock_features)

    def _setup_status_bar(self):
        """Setup status bar."""
        self._status_bar = QStatusBar()
        self.setStatusBar(self._status_bar)
        
        # Image info
        self._image_label = QLabel("No image")
        self._status_bar.addWidget(self._image_label)
        
        # Spacer
        self._status_bar.addWidget(QLabel(""), 1)
        
        # Zoom
        self._zoom_label = QLabel("100%")
        self._status_bar.addPermanentWidget(self._zoom_label)
        
        # Save state
        self._save_label = QLabel("●")
        self._save_label.setStyleSheet("color: green;")
        self._status_bar.addPermanentWidget(self._save_label)
        
        # SAM device
        self._sam_label = QLabel("SAM: Not loaded")
        self._status_bar.addPermanentWidget(self._sam_label)
    
    def _setup_shortcuts(self):
        """Setup keyboard shortcuts."""
        # Navigation
        from PySide6.QtGui import QShortcut
        
        QShortcut("Right", self, self._next_image)
        QShortcut("Left", self, self._prev_image)
        QShortcut("D", self, self._next_image)
        QShortcut("A", self, self._prev_image)
    
    def _connect_signals(self):
        """Connect internal signals."""
        # Canvas signals
        self._canvas.zoom_changed.connect(self._on_zoom_changed)
        self._canvas.prev_image_requested.connect(self._prev_image)
        self._canvas.next_image_requested.connect(self._next_image)
        self._scene.annotation_selected.connect(self._on_annotation_selected)
        self._scene.vertex_moved.connect(self._on_vertex_moved)
        
        # Tool mouse event signals from canvas
        self._canvas.tool_mouse_press.connect(self._on_tool_mouse_press)
        self._canvas.tool_mouse_move.connect(self._on_tool_mouse_move)
        self._canvas.tool_mouse_release.connect(self._on_tool_mouse_release)
        
        # Select tool vertex editing signals
        select_tool = self._tools[ToolType.SELECT]
        select_tool.vertex_added.connect(self._on_vertex_added)
        select_tool.vertex_removed.connect(self._on_vertex_removed)
        
        # Double-click for vertex add
        self._canvas.tool_mouse_double_click.connect(self._on_tool_mouse_double_click)
        
        # Key events for tools
        self._canvas.tool_key_press.connect(self._on_tool_key_press)
        
        # Panel signals
        self._class_panel.class_selected.connect(self._on_class_selected)
        self._class_panel.class_added.connect(self._on_class_added)
        self._class_panel.class_removed.connect(self._on_class_removed)
        self._class_panel.class_modified.connect(self._on_class_modified)
        self._annotation_panel.annotation_selected.connect(self._on_annotation_panel_selected)
        self._annotation_panel.annotation_visibility_changed.connect(self._on_visibility_changed)
        self._annotation_panel.delete_requested.connect(self._delete_annotation)
    
    def _on_tool_mouse_press(self, event, scene_pos):
        """Forward mouse press to active tool."""
        if self._current_tool:
            self._current_tool.mouse_press(event, scene_pos)
    
    def _on_tool_mouse_move(self, event, scene_pos):
        """Forward mouse move to active tool."""
        if self._current_tool:
            self._current_tool.mouse_move(event, scene_pos)
    
    def _on_tool_mouse_release(self, event, scene_pos):
        """Forward mouse release to active tool."""
        if self._current_tool:
            self._current_tool.mouse_release(event, scene_pos)
    
    def _on_tool_mouse_double_click(self, event, scene_pos):
        """Forward mouse double-click to active tool."""
        if self._current_tool and hasattr(self._current_tool, 'mouse_double_click'):
            self._current_tool.mouse_double_click(event, scene_pos)
    
    def _on_tool_key_press(self, event):
        """Forward key press to active tool."""
        if self._current_tool:
            self._current_tool.key_press(event)
    
    def _restore_state(self):
        """Restore application state from settings."""
        # Restore window geometry
        try:
            geometry = self._settings.value("geometry")
            if geometry:
                self.restoreGeometry(geometry)
            
            state = self._settings.value("windowState")
            if state:
                self.restoreState(state)
        except Exception as e:
            print(f"[Warning] Failed to restore window state: {e}")
        
        # Restore last project - wrap in try/except to prevent crash on corrupted data
        try:
            last_project = self._settings.value("lastProject")
            if last_project and Path(last_project).exists():
                self._load_project_from_path(last_project)
        except Exception as e:
            print(f"[Warning] Failed to restore last project: {e}")
            # Clear the corrupted setting
            self._settings.remove("lastProject")
    
    def _save_state(self):
        """Save application state."""
        self._settings.setValue("geometry", self.saveGeometry())
        self._settings.setValue("windowState", self.saveState())
        
        if self._project and self._project.root_path:
            self._settings.setValue("lastProject", self._project.root_path)
    
    # Tool handling
    def _set_tool(self, tool_type: ToolType):
        """Switch to a different tool."""
        if self._current_tool:
            self._current_tool.deactivate()
        
        self._current_tool = self._tools[tool_type]
        self._current_tool.activate()
        
        # Update toolbar
        for tt, action in self._tool_actions.items():
            action.setChecked(tt == tool_type)

        # Load the SAM3 point/box model up front so the first click is fast
        if tool_type == ToolType.SAM3_INTERACTIVE:
            self._ensure_sam3_interactive_loaded()
        elif tool_type == ToolType.BRUSH:
            self._tools[ToolType.BRUSH].set_target(self._selected_annotation())
        elif tool_type == ToolType.KEYPOINT:
            # Continue the selected instance, if one is selected
            self._tools[ToolType.KEYPOINT].set_target(self._selected_annotation())
            self._keypoint_dock.show()
            self._keypoint_dock.raise_()
    
    # Project handling
    def _new_project(self):
        """Create a new project."""
        if self._project and not self._confirm_discard():
            return
        
        from PySide6.QtWidgets import QInputDialog
        name, ok = QInputDialog.getText(
            self, "New Project", "Project name:", text="Untitled Project"
        )
        if not ok:
            return
        
        self._project = Project(name=name.strip() or "Untitled Project")
        self._update_ui()
    
    def _open_project(self):
        """Open an existing project."""
        if self._project and not self._confirm_discard():
            return
        
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Open Project",
            "",
            "Project Files (*.json)"
        )
        if file_path:
            self._load_project_from_file(file_path)
    
    def _open_folder(self):
        """Open a folder of images as a new project."""
        if self._project and not self._confirm_discard():
            return
        
        path = QFileDialog.getExistingDirectory(
            self, "Open Image Folder"
        )
        if path:
            self._project = Project(name=Path(path).name, root_path=path)
            self._project_file_path = ""
            image_paths = ProjectIO.scan_images(path)
            
            for img_path in image_paths:
                self._project.images.append(ImageEntry(path=img_path))
            
            if self._project.images:
                self._load_current_image()
            
            self._update_ui()
    
    def _load_project_from_file(self, file_path: str):
        """Load project from a .json file path."""
        project = ProjectIO.load_from_file(file_path)
        
        if project:
            self._project = project
            self._project_file_path = file_path
            if self._project.images:
                self._load_current_image()
            self._update_ui()
            self._start_autosave()
            self._remember_recent(file_path)
        else:
            QMessageBox.warning(
                self, "Error",
                f"Could not load project from:\n{file_path}"
            )
    
    def _load_project_from_path(self, path: str):
        """Load project from path (directory-based, for backwards compatibility)."""
        # Check for crash recovery
        if ProjectIO.has_autosave(path):
            reply = QMessageBox.question(
                self, "Recovery",
                "An autosave was found. Recover unsaved changes?",
                QMessageBox.Yes | QMessageBox.No
            )
            if reply == QMessageBox.Yes:
                self._project = ProjectIO.recover_autosave(path)
            else:
                self._project = ProjectIO.load_project(path)
                ProjectIO.clear_autosave(path)
        else:
            self._project = ProjectIO.load_project(path)
        
        if self._project:
            self._project_file_path = str(Path(path) / "project.json")
            if self._project.images:
                self._load_current_image()
            self._update_ui()
            self._start_autosave()
    
    def _save_project(self):
        """Save the current project."""
        if not self._project:
            return
        
        # If we already have a file path, save directly
        if hasattr(self, '_project_file_path') and self._project_file_path:
            if ProjectIO.save_to_file(self._project, self._project_file_path):
                self._update_save_state(clean=True)
                self._update_status("Project saved")
                self._update_title()
                self._remember_recent(self._project_file_path)
            return
        
        # Otherwise prompt for location
        self._save_project_as()
    
    def _save_project_as(self):
        """Save the project to a new location."""
        if not self._project:
            return
        
        default_name = f"{self._project.name}.json"
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Project",
            default_name,
            "Project Files (*.json)"
        )
        if not file_path:
            return
        
        # Update project name from chosen filename
        self._project.name = Path(file_path).stem
        self._project.root_path = str(Path(file_path).parent)
        self._project_file_path = file_path
        
        if ProjectIO.save_to_file(self._project, file_path):
            self._update_save_state(clean=True)
            self._update_status("Project saved")
            self._update_title()
            self._remember_recent(file_path)
    
    def _autosave(self):
        """Autosave project."""
        if self._project and self._project.root_path:
            ProjectIO.autosave_project(self._project)
    
    def _start_autosave(self):
        """Start autosave timer."""
        if self._project and self._project.autosave_enabled:
            self._autosave_timer.start(self._project.autosave_interval * 1000)
    
    def _confirm_discard(self) -> bool:
        """Confirm discarding unsaved changes."""
        if not self._project:
            return True
        
        has_changes = any(img.dirty for img in self._project.images)
        if not has_changes:
            return True
        
        reply = QMessageBox.question(
            self, "Unsaved Changes",
            "You have unsaved changes. Discard them?",
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel
        )
        
        if reply == QMessageBox.Save:
            self._save_project()
            return True
        elif reply == QMessageBox.Discard:
            return True
        return False
    
    # Image navigation
    def _load_current_image(self):
        """Load the current image into the canvas."""
        if not self._project or not self._project.current_image:
            return
        
        # Reset active tool state before switching images
        # This ensures tools like SmartPolygonTool clean up their
        # visual items before the scene is cleared
        if self._current_tool:
            self._current_tool.cancel()
        
        # Clear selection state when switching images
        self._selected_annotation_id = None
        
        image = self._project.current_image
        if self._scene.load_image(image.path):
            # Get image dimensions
            w, h = self._scene.image_size
            image.width = w
            image.height = h
            self._properties_panel.set_image_size(w, h)
            
            # Load annotations
            self._scene.clear_annotations()
            for ann in image.annotations:
                if isinstance(ann, PolygonAnnotation):
                    self._scene.add_polygon(ann)
                elif isinstance(ann, OBBAnnotation):
                    self._scene.add_obb(ann)
                else:
                    self._scene.add_bbox(ann)
            
            self._canvas.fit_in_view()
            self._update_image_label()
            self._annotation_panel.set_annotations(image.annotations)
            self._on_image_loaded_features()
    
    def _next_image(self):
        """Go to next image."""
        if self._project:
            # Auto-accept in-progress tool work before changing image index
            if self._current_tool:
                self._current_tool.on_image_changing()
            if self._project.next_image():
                self._load_current_image()
    
    def _prev_image(self):
        """Go to previous image."""
        if self._project:
            # Auto-accept in-progress tool work before changing image index
            if self._current_tool:
                self._current_tool.on_image_changing()
            if self._project.prev_image():
                self._load_current_image()
    
    # Image rotation
    def _rotate_current_image(self, angle: float,
                              mode: RotationMode = RotationMode.EXPAND):
        """Rotate the current image file by `angle` degrees clockwise."""
        if not self._project or not self._project.current_image:
            self._update_status("No image to rotate")
            return
        
        # Commit in-progress tool work (e.g. pending SAM mask) so it rotates too
        if self._current_tool:
            self._current_tool.on_image_changing()
            self._current_tool.cancel()
        
        entry = self._project.current_image
        path = entry.path
        try:
            before_bytes = Path(path).read_bytes()
        except OSError as e:
            QMessageBox.warning(self, "Rotate Image", f"Cannot read image:\n{e}")
            return
        
        image = read_image(path)
        if image is None:
            QMessageBox.warning(self, "Rotate Image", f"Cannot decode image:\n{path}")
            return
        
        h, w = image.shape[:2]
        matrix, new_w, new_h = rotation_geometry(w, h, angle, mode)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            after_bytes = encode_image(rotate_pixels(image, angle, mode), path)
        finally:
            QApplication.restoreOverrideCursor()
        if after_bytes is None:
            QMessageBox.warning(self, "Rotate Image",
                                f"Cannot save images of type '{Path(path).suffix}'")
            return
        
        _, dropped = transform_annotations(entry.annotations, matrix, new_w, new_h)
        if dropped:
            reply = QMessageBox.question(
                self, "Rotate Image",
                f"{dropped} annotation(s) would fall completely outside the "
                f"rotated image and be removed.\nContinue?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No
            )
            if reply != QMessageBox.Yes:
                return
        
        backup_original(path)
        
        cmd = RotateImageCommand(entry, f"Rotate image {angle:+g}°",
                                 before_bytes, after_bytes,
                                 (w, h), (new_w, new_h), matrix,
                                 self._handle_rotation_command)
        self._undo_stack.push(cmd)
    
    def _handle_rotation_command(self, action: str, entry, arg):
        """Callback from RotateImageCommand after the file was rewritten."""
        if action == "rotate_failed":
            QMessageBox.warning(self, "Rotate Image",
                                f"Could not write {entry.filename}:\n{arg}")
            return
        
        # File contents changed: drop anything cached for the old pixels
        QPixmapCache.clear()
        self._sam_service.invalidate_image(entry.path)
        if self._sam3_interactive_service:
            self._sam3_interactive_service.invalidate_image(entry.path)
        
        if self._project and entry is self._project.current_image:
            self._load_current_image()
        self._update_save_state(clean=False)
        
        msg = f"{entry.filename}: {entry.width}x{entry.height}"
        if arg:
            msg += f" ({arg} annotation(s) outside the image were removed)"
        self._update_status(msg)
    
    def _show_straighten_dialog(self, initial_angle: float = 0.0):
        """Fine-angle rotation with live preview and alignment grid."""
        if not self._project or not self._project.current_image:
            self._update_status("No image to straighten")
            return
        
        if self._current_tool:
            self._current_tool.on_image_changing()
            self._current_tool.cancel()
        
        try:
            mode = RotationMode(self._settings.value("straightenMode", RotationMode.EXPAND.value))
        except ValueError:
            mode = RotationMode.EXPAND
        show_grid = self._settings.value("straightenGrid", True, type=bool)
        
        w, h = self._scene.image_size
        
        def preview(angle, preview_mode):
            frame = None
            if preview_mode != RotationMode.EXPAND:
                _, new_w, new_h = rotation_geometry(w, h, angle, preview_mode)
                frame = (new_w, new_h)
            self._canvas.set_preview_rotation(angle, frame)
        
        dialog = StraightenDialog(initial_angle, mode, show_grid, self)
        dialog.preview_changed.connect(preview)
        dialog.grid_toggled.connect(self._canvas.set_grid_visible)
        
        # Keep the dialog out of the way of the image
        canvas_tr = self._canvas.mapToGlobal(self._canvas.rect().topRight())
        dialog.adjustSize()
        dialog.move(canvas_tr.x() - dialog.width() - 20, canvas_tr.y() + 20)
        
        accepted = dialog.exec() == StraightenDialog.Accepted
        
        self._canvas.clear_preview_rotation()
        self._canvas.set_grid_visible(self._grid_action.isChecked())
        self._settings.setValue("straightenMode", dialog.mode.value)
        self._settings.setValue("straightenGrid", dialog.show_grid)
        
        if accepted and abs(dialog.angle) >= 0.05:
            self._rotate_current_image(dialog.angle, dialog.mode)
    
    def _on_align_line_drawn(self, x1: float, y1: float, x2: float, y2: float):
        """Straighten so the drawn line becomes horizontal or vertical."""
        angle = angle_to_nearest_axis(x1, y1, x2, y2)
        self._set_tool(ToolType.SELECT)
        if abs(angle) < 0.05:
            self._update_status("Image is already aligned with that line")
            return
        self._show_straighten_dialog(angle)
    
    # Annotation handling
    def _on_polygon_created(self, annotation: PolygonAnnotation):
        """Handle new polygon from tool."""
        print(f"[MainWindow] _on_polygon_created called with annotation id={annotation.id}")
        if not self._project or not self._project.current_image:
            print("[MainWindow] No project/image, returning")
            return
        
        # Use undo command
        print(f"[MainWindow] Pushing CreatePolygonCommand")
        cmd = CreatePolygonCommand(annotation, self._handle_command)
        self._undo_stack.push(cmd)
    
    def _on_bbox_created(self, annotation: BBoxAnnotation):
        """Handle new bbox from tool."""
        if not self._project or not self._project.current_image:
            return
        
        cmd = CreateBBoxCommand(annotation, self._handle_command)
        self._undo_stack.push(cmd)
    
    def _on_obb_created(self, annotation: OBBAnnotation):
        """Handle new OBB from tool."""
        if not self._project or not self._project.current_image:
            return
        
        cmd = CreateOBBCommand(annotation, self._handle_command)
        self._undo_stack.push(cmd)
    
    def _handle_command(self, action: str, *args):
        """Handle undo/redo command callbacks."""
        print(f"[MainWindow] _handle_command called: action={action}")
        if not self._project or not self._project.current_image:
            return
        
        image = self._project.current_image
        
        if action == "create_polygon":
            annotation = args[0]
            print(f"[MainWindow] Adding polygon {annotation.id} to image and scene")
            image.add_annotation(annotation)
            self._scene.add_polygon(annotation)
        
        elif action == "delete_polygon":
            ann_id = args[0]
            image.remove_annotation(ann_id)
            self._scene.remove_polygon(ann_id)
        
        elif action == "create_bbox":
            annotation = args[0]
            image.add_annotation(annotation)
            self._scene.add_bbox(annotation)
        
        elif action == "delete_bbox":
            ann_id = args[0]
            image.remove_annotation(ann_id)
            self._scene.remove_bbox(ann_id)
        
        elif action == "create_obb":
            annotation = args[0]
            image.add_annotation(annotation)
            self._scene.add_obb(annotation)
        
        elif action == "delete_obb":
            ann_id = args[0]
            image.remove_annotation(ann_id)
            self._scene.remove_obb(ann_id)
        
        print(f"[MainWindow] Updating annotation panel with {len(image.annotations)} annotations")
        self._annotation_panel.set_annotations(image.annotations)
        self._update_save_state(clean=False)
        
        # After deletion, clean up orphaned classes
        if action.startswith("delete_"):
            self._cleanup_orphaned_classes()
    
    def _cleanup_orphaned_classes(self):
        """Remove classes that no longer have any annotations using them."""
        if not self._project:
            return
        
        # Collect all class IDs still in use across all images
        used_class_ids = set()
        for img in self._project.images:
            for ann in img.annotations:
                used_class_ids.add(ann.class_id)
        
        # Find orphaned classes (a class with a keypoint schema is kept: the schema is work too)
        orphaned = [c for c in self._project.classes
                    if c.id not in used_class_ids and c.keypoints is None]
        used_class_ids |= {c.id for c in self._project.classes if c.keypoints is not None}
        if not orphaned:
            return
        
        # Remove orphaned classes
        self._project.classes = [c for c in self._project.classes if c.id in used_class_ids]
        self._class_panel.set_classes(self._project.classes)
        self._properties_panel.set_classes(self._project.classes)
        
        for c in orphaned:
            print(f"[MainWindow] Removed orphaned class: [{c.id}] {c.name}")
    
    def _on_annotation_selected(self, ann_id: str):
        """Handle annotation selection from scene (scene already updated visuals)."""
        # Track selected annotation
        self._selected_annotation_id = ann_id
        
        # Don't call self._scene.select_annotation - it already did the selection
        # Just update other panels
        self._annotation_panel.select_annotation(ann_id)

        if self._project and self._project.current_image:
            ann = self._project.current_image.get_annotation(ann_id)
            self._properties_panel.set_annotation(ann)
            self._on_selection_changed_features(ann)
            
            # Highlight corresponding class in the class panel
            if ann:
                self._class_panel.select_class_by_id(ann.class_id)
                self._scene._show_vertex_handles(ann)
    
    def _on_annotation_panel_selected(self, ann_id: str):
        """Handle annotation selection from panel (need to update scene visuals)."""
        # Track selected annotation
        self._selected_annotation_id = ann_id
        
        # Tell scene to update visual selection (deselect previous, select new)
        self._scene.select_annotation(ann_id)

        if self._project and self._project.current_image:
            ann = self._project.current_image.get_annotation(ann_id)
            self._properties_panel.set_annotation(ann)
            self._on_selection_changed_features(ann)
            
            # Highlight corresponding class in the class panel
            if ann:
                self._class_panel.select_class_by_id(ann.class_id)
                self._scene._show_vertex_handles(ann)
    
    def _on_visibility_changed(self, ann_id: str, visible: bool):
        """Handle annotation visibility change."""
        if self._project and self._project.current_image:
            ann = self._project.current_image.get_annotation(ann_id)
            if ann:
                if isinstance(ann, PolygonAnnotation):
                    self._scene.update_polygon(ann)
                elif isinstance(ann, OBBAnnotation):
                    self._scene.update_obb(ann)
                else:
                    self._scene.update_bbox(ann)
    
    def _on_vertex_moved(self, ann_id: str, vertex_idx: int, x: float, y: float):
        """Handle vertex move from canvas."""
        if self._project and self._project.current_image:
            ann = self._project.current_image.get_annotation(ann_id)
            # Handles are also repositioned programmatically (e.g. after undo);
            # a "move" to where the corner already is changes nothing
            corners = self._scene._get_annotation_corner_points(ann) if ann else []
            if 0 <= vertex_idx < len(corners) and tuple(corners[vertex_idx]) == (x, y):
                return
            if ann and isinstance(ann, PolygonAnnotation):
                if 0 <= vertex_idx < len(ann.points):
                    ann.points[vertex_idx] = (x, y)
                    ann.touch()
                    self._project.current_image.dirty = True
                    self._update_save_state(clean=False)
                    # Update the polygon visual in real-time
                    self._scene.update_polygon(ann)
            elif ann and isinstance(ann, BBoxAnnotation):
                # Map corner index to bbox resize (opposite corner stays fixed)
                # Corners: 0=TL, 1=TR, 2=BR, 3=BL
                old_x, old_y = ann.x, ann.y
                old_r, old_b = ann.x + ann.width, ann.y + ann.height
                
                if vertex_idx == 0:    # TL moved
                    new_x, new_y, new_r, new_b = x, y, old_r, old_b
                elif vertex_idx == 1:  # TR moved
                    new_x, new_y, new_r, new_b = old_x, y, x, old_b
                elif vertex_idx == 2:  # BR moved
                    new_x, new_y, new_r, new_b = old_x, old_y, x, y
                elif vertex_idx == 3:  # BL moved
                    new_x, new_y, new_r, new_b = x, old_y, old_r, y
                else:
                    return
                
                # Normalize so width/height are positive
                ann.x = min(new_x, new_r)
                ann.y = min(new_y, new_b)
                ann.width = abs(new_r - new_x)
                ann.height = abs(new_b - new_y)
                if isinstance(ann, KeypointAnnotation):
                    ann.auto_box = False  # The user sized the box: it stops following the points
                ann.touch()
                self._project.current_image.dirty = True
                self._update_save_state(clean=False)
                self._scene.update_bbox(ann)
            elif ann and isinstance(ann, OBBAnnotation):
                if 0 <= vertex_idx < len(ann.points):
                    ann.points[vertex_idx] = (x, y)
                    ann.touch()
                    self._project.current_image.dirty = True
                    self._update_save_state(clean=False)
                    self._scene.update_obb(ann)
            if ann:
                self._shape_edited(ann)

    def _shape_edited(self, ann):
        """The shape no longer matches its SAM mask; keep Properties current."""
        ann.mask_area = None
        if ann.id == self._selected_annotation_id:
            self._properties_panel.refresh_geometry()

    def _on_vertex_added(self, ann_id: str, insert_idx: int, x: float, y: float):
        """Handle adding a new vertex to polygon."""
        if not self._project or not self._project.current_image:
            return
        
        ann = self._project.current_image.get_annotation(ann_id)
        if ann and isinstance(ann, PolygonAnnotation):
            before = self._geometry_snapshot(ann)
            # Insert new vertex
            ann.points.insert(insert_idx, (x, y))
            ann.touch()
            
            # Refresh scene
            self._scene.update_polygon(ann)
            self._scene._show_vertex_handles(ann)
            
            self._project.current_image.dirty = True
            self._update_save_state(clean=False)
            self._shape_edited(ann)
            self._record_geometry_edit(ann, before, "Add vertex")
            print(f"[MainWindow] Added vertex at index {insert_idx}")
    
    def _on_vertex_removed(self, ann_id: str, vertex_idx: int):
        """Handle removing a vertex from polygon."""
        if not self._project or not self._project.current_image:
            return
        
        ann = self._project.current_image.get_annotation(ann_id)
        if ann and isinstance(ann, PolygonAnnotation):
            # Don't allow removing if polygon would become invalid (<3 points)
            if len(ann.points) <= 3:
                self._update_status("Cannot remove: polygon needs at least 3 vertices")
                return
            
            if 0 <= vertex_idx < len(ann.points):
                before = self._geometry_snapshot(ann)
                # Remove vertex
                ann.points.pop(vertex_idx)
                ann.touch()
                
                # Refresh scene
                self._scene.update_polygon(ann)
                self._scene._show_vertex_handles(ann)
                
                self._project.current_image.dirty = True
                self._update_save_state(clean=False)
                self._shape_edited(ann)
                self._record_geometry_edit(ann, before, "Remove vertex")
                print(f"[MainWindow] Removed vertex at index {vertex_idx}")
    
    def _delete_selected(self):
        """Delete selected annotation."""
        # Get selection from scene
        ann_id = self._scene._selected_annotation_id
        if ann_id:
            self._delete_annotation(ann_id)
    
    def _delete_annotation(self, ann_id: str):
        """Delete an annotation by ID."""
        if not self._project or not self._project.current_image:
            return
        
        ann = self._project.current_image.get_annotation(ann_id)
        if not ann:
            return
        
        if isinstance(ann, PolygonAnnotation):
            cmd = DeletePolygonCommand(ann, self._handle_command)
        elif isinstance(ann, OBBAnnotation):
            cmd = DeleteOBBCommand(ann, self._handle_command)
        else:
            from .commands import DeleteBBoxCommand
            cmd = DeleteBBoxCommand(ann, self._handle_command)
        
        self._undo_stack.push(cmd)
    
    def _delete_all_annotations(self):
        """Delete all annotations on current image."""
        if not self._project or not self._project.current_image:
            return
        
        annotations = self._project.current_image.annotations.copy()
        if not annotations:
            return
        
        # Confirm deletion
        reply = QMessageBox.question(
            self, "Delete All",
            f"Delete all {len(annotations)} annotations on this image?",
            QMessageBox.Yes | QMessageBox.No
        )
        if reply != QMessageBox.Yes:
            return
        
        # Delete each annotation (with undo support)
        self._undo_stack.beginMacro("Delete all annotations")
        for ann in annotations:
            if isinstance(ann, PolygonAnnotation):
                cmd = DeletePolygonCommand(ann, self._handle_command)
            elif isinstance(ann, OBBAnnotation):
                cmd = DeleteOBBCommand(ann, self._handle_command)
            else:
                from .commands import DeleteBBoxCommand
                cmd = DeleteBBoxCommand(ann, self._handle_command)
            self._undo_stack.push(cmd)
        self._undo_stack.endMacro()
    
    def _on_class_selected(self, class_id: int, name: str, color: str):
        """Handle class selection."""
        # Update tools with selected class
        for tool in self._tools.values():
            if hasattr(tool, 'set_class'):
                tool.set_class(class_id, name, color)
        
        if not self._project or not self._project.current_image:
            return
        
        # If an annotation is selected, reassign its label to the clicked class
        if self._selected_annotation_id:
            ann = self._project.current_image.get_annotation(self._selected_annotation_id)
            if ann:
                old_class_id = ann.class_id
                ann.class_id = class_id
                ann.class_name = name
                ann.color = color
                if old_class_id != class_id:
                    self._remap_instance_to_class(ann, old_class_id)
                ann.touch()
                
                # Update scene visual
                if isinstance(ann, OBBAnnotation):
                    self._scene.update_obb(ann)
                elif isinstance(ann, PolygonAnnotation):
                    self._scene.update_polygon(ann)
                elif isinstance(ann, BBoxAnnotation):
                    self._scene.update_bbox(ann)
                
                # Refresh panels
                self._annotation_panel.set_annotations(self._project.current_image.annotations)
                self._properties_panel.set_annotation(ann)
                self._on_selection_changed_keypoints(ann)
                self._update_save_state(clean=False)
                return
        
        # No annotation selected — find and select the first annotation with this class
        for ann in self._project.current_image.annotations:
            if ann.class_id == class_id:
                self._selected_annotation_id = ann.id
                self._scene.select_annotation(ann.id)
                self._annotation_panel.select_annotation(ann.id)
                self._properties_panel.set_annotation(ann)
                self._scene._show_vertex_handles(ann)
                break
    
    def _on_class_added(self, class_def):
        """Handle new class added."""
        if self._project:
            # Add to project if not already there
            if not self._project.get_class_by_id(class_def.id):
                self._project.classes.append(class_def)
            self._properties_panel.set_classes(self._project.classes)
            self._update_save_state(clean=False)
            print(f"[MainWindow] Class added: {class_def.name}")
    
    def _on_class_removed(self, class_id: int):
        """Handle class removed — delete all annotations using this class."""
        if not self._project:
            return
        
        # Count affected annotations
        affected_count = 0
        for img in self._project.images:
            for ann in img.annotations:
                if ann.class_id == class_id:
                    affected_count += 1
        
        if affected_count > 0:
            reply = QMessageBox.question(
                self, "Delete Class",
                f"{affected_count} annotation(s) use this class.\n"
                f"Delete the class and all its annotations?",
                QMessageBox.Yes | QMessageBox.No
            )
            if reply != QMessageBox.Yes:
                # User cancelled — restore the class panel
                self._class_panel.set_classes(self._project.classes)
                return
            
            # Remove annotations using this class from all images
            for img in self._project.images:
                img.annotations = [a for a in img.annotations if a.class_id != class_id]
            
            # Remove from canvas for current image
            if self._project.current_image:
                self._scene.clear_annotations()
                for ann in self._project.current_image.annotations:
                    if isinstance(ann, OBBAnnotation):
                        self._scene.add_obb(ann)
                    elif isinstance(ann, PolygonAnnotation):
                        self._scene.add_polygon(ann)
                    elif isinstance(ann, BBoxAnnotation):
                        self._scene.add_bbox(ann)
                self._annotation_panel.set_annotations(self._project.current_image.annotations)
        
        # Clear selection if it was on this class
        self._selected_annotation_id = None
        
        self._project.classes = [c for c in self._project.classes if c.id != class_id]
        self._properties_panel.set_classes(self._project.classes)
        self._properties_panel.set_annotation(None)
        self._update_save_state(clean=False)
        print(f"[MainWindow] Class removed: id={class_id}, deleted {affected_count} annotation(s)")
    
    def _on_class_modified(self, class_def):
        """Handle class modified."""
        if self._project:
            # Update existing class
            for i, c in enumerate(self._project.classes):
                if c.id == class_def.id:
                    self._project.classes[i] = class_def
                    break
            
            # Update annotations across ALL images with this class
            for img in self._project.images:
                for ann in img.annotations:
                    if ann.class_id == class_def.id:
                        ann.class_name = class_def.name
                        ann.color = class_def.color
            
            if self._project.current_image:
                # Refresh annotation panel
                self._annotation_panel.set_annotations(self._project.current_image.annotations)
                
                # Refresh scene visuals for current image
                for ann in self._project.current_image.annotations:
                    if ann.class_id == class_def.id:
                        if isinstance(ann, OBBAnnotation):
                            self._scene.update_obb(ann)
                        elif isinstance(ann, PolygonAnnotation):
                            self._scene.update_polygon(ann)
                        elif isinstance(ann, BBoxAnnotation):
                            self._scene.update_bbox(ann)
            
            self._properties_panel.set_classes(self._project.classes)
            self._update_save_state(clean=False)
            print(f"[MainWindow] Class modified: {class_def.name}")
    
    # Export
    def _export_yolo_detection(self):
        """Export to YOLO detection format."""
        self._export_with_split("Export YOLO Detection", "detect")
    
    def _export_yolo_segmentation(self):
        """Export to YOLO segmentation format."""
        self._export_with_split("Export YOLO Segmentation", "segment")
    
    def _export_with_split(self, title: str, fmt: str, pose_options=None):
        """Ask for train/val/test split, then export images + labels per split."""
        if not self._project or not self._project.images:
            QMessageBox.information(self, title, "No images to export.")
            return

        # Commit in-progress tool work (e.g. pending SAM mask) so it is exported
        if self._current_tool:
            self._current_tool.on_image_changing()

        from .io.dataset_split import exportable_images
        num_total = len(self._project.images)
        num_labeled = len(exportable_images(self._project, False, fmt))
        
        try:
            ratios = tuple(int(v) for v in self._settings.value(
                "exportSplitRatios", list(DEFAULT_RATIOS)))
            if len(ratios) != 3:
                raise ValueError
        except (TypeError, ValueError):
            ratios = DEFAULT_RATIOS
        settings = SplitSettings(
            ratios=ratios,
            seed=int(self._settings.value("exportSplitSeed", 42)),
            include_unlabeled=self._settings.value("exportSplitUnlabeled", False, type=bool),
        )
        
        dialog = SplitDialog(title, num_labeled, num_total, settings, self)
        if dialog.exec() != SplitDialog.Accepted:
            return
        settings = dialog.settings
        self._settings.setValue("exportSplitRatios", list(settings.ratios))
        self._settings.setValue("exportSplitSeed", settings.seed)
        self._settings.setValue("exportSplitUnlabeled", settings.include_unlabeled)
        
        path = QFileDialog.getExistingDirectory(self, f"{title} — choose output folder")
        if not path:
            return
        
        existing = existing_dataset_dirs(path, fmt)
        if existing:
            reply = QMessageBox.question(
                self, title,
                "The output folder already contains a dataset:\n  "
                + "\n  ".join(existing[:6])
                + "\n\nFiles with the same name will be overwritten and old files "
                  "will stay mixed in. Continue anyway?\n"
                  "(Tip: choose an empty folder for a clean dataset.)",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No
            )
            if reply != QMessageBox.Yes:
                return
        
        progress = QProgressDialog("Exporting images and labels...", "Cancel", 0, 0, self)
        progress.setWindowTitle(title)
        progress.setWindowModality(Qt.WindowModal)
        progress.setMinimumDuration(300)
        
        def on_progress(done: int, total: int) -> bool:
            progress.setMaximum(total)
            progress.setValue(done)
            QApplication.processEvents()
            return not progress.wasCanceled()
        
        try:
            counts = export_split(self._project, path, fmt, settings, on_progress, pose_options=pose_options)
        except ExportCancelled:
            progress.close()
            QMessageBox.information(self, title, "Export cancelled (partially written files remain).")
            return
        except Exception as e:
            progress.close()
            import traceback
            traceback.print_exc()
            QMessageBox.warning(self, title, f"Export failed:\n{e}")
            return
        progress.close()
        
        QMessageBox.information(
            self, title,
            f"Exported {sum(counts.values())} images to:\n{path}\n\n"
            f"train: {counts['train']}\nval: {counts['val']}\ntest: {counts['test']}"
        )
    
    def _export_coco(self):
        """Export to COCO JSON."""
        if not self._project:
            return

        # With keypoint instances, show what will happen to them first
        from .io.keypoint_io import keypoint_instances
        if any(keypoint_instances(img) for img in self._project.images):
            from .widgets.keypoint_widgets import PoseExportDialog
            self._commit_tool_work()
            dialog = PoseExportDialog(self._project, "coco", self)
            dialog.issue_activated.connect(self._go_to_image_by_name)
            if dialog.exec() != PoseExportDialog.Accepted:
                return

        path, _ = QFileDialog.getSaveFileName(
            self, "Export COCO JSON", "", "JSON Files (*.json)"
        )
        if path:
            if COCOExporter.export(self._project, path):
                QMessageBox.information(self, "Export", "COCO export complete!")
            else:
                QMessageBox.warning(self, "Export", "Export failed!")
    
    def _export_sam2(self):
        """Export to SAM 2 format."""
        self._export_with_split("Export SAM 2", "sam2")
    
    def _export_yolo_obb(self):
        """Export to YOLO OBB format."""
        self._export_with_split("Export YOLO OBB", "obb")
    
    def _import_yolo_labels(self):
        """Import YOLO labels from a file."""
        if not self._project or not self._project.current_image:
            QMessageBox.warning(self, "Import", "No image loaded")
            return
        
        image = self._project.current_image
        
        # First try to find label file automatically
        label_file = YOLOExporter.find_label_file(image.path)
        
        if label_file:
            reply = QMessageBox.question(
                self, "Import YOLO Labels",
                f"Found label file:\n{label_file}\n\nImport these labels?",
                QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel
            )
            if reply == QMessageBox.Cancel:
                return
            elif reply == QMessageBox.No:
                label_file = None
        
        # Browse for file if not found or user clicked No
        if not label_file:
            label_file, _ = QFileDialog.getOpenFileName(
                self, "Select YOLO Label File", "", "Text Files (*.txt)"
            )
            if not label_file:
                return
        
        # Try to find a labelmap.txt / classes.txt near the label file
        labelmap_names = YOLOExporter.find_labelmap(label_file)
        
        # Use labelmap names if found, otherwise fall back to project class names
        if labelmap_names:
            class_names = labelmap_names
        else:
            class_names = [c.name for c in sorted(self._project.classes, key=lambda x: x.id)]
        
        # Import labels (now returns tuple)
        annotations, discovered_class_ids = YOLOExporter.import_labels(label_file, image, class_names)
        
        if not annotations:
            QMessageBox.warning(self, "Import", "No valid annotations found in file")
            return
        
        # Auto-create missing classes from discovered IDs
        classes_created = 0
        for cid in sorted(discovered_class_ids):
            if not self._project.get_class_by_id(cid):
                # Use labelmap name if available, otherwise numeric ID
                if labelmap_names and cid < len(labelmap_names):
                    name = labelmap_names[cid]
                else:
                    name = str(cid)
                cls = ClassDefinition(cid, name)
                self._project.classes.append(cls)
                classes_created += 1
        
        if classes_created > 0:
            # Sort classes by ID for consistency
            self._project.classes.sort(key=lambda c: c.id)
            self._class_panel.set_classes(self._project.classes)
            self._properties_panel.set_classes(self._project.classes)
        
        # Add annotations to image and scene
        for ann in annotations:
            # Map class color and name from project
            project_class = self._project.get_class_by_id(ann.class_id)
            if project_class:
                ann.color = project_class.color
                ann.class_name = project_class.name
            
            image.add_annotation(ann)
            
            if isinstance(ann, PolygonAnnotation):
                self._scene.add_polygon(ann)
            else:
                self._scene.add_bbox(ann)
        
        self._annotation_panel.set_annotations(image.annotations)
        self._update_save_state(clean=False)
        
        msg = f"Imported {len(annotations)} annotations"
        if classes_created > 0:
            msg += f" ({classes_created} new class(es) created)"
        if labelmap_names:
            msg += f"\nUsing label map with {len(labelmap_names)} class(es)"
        QMessageBox.information(self, "Import", msg)
    
    def _import_yolo_obb_labels(self):
        """Import YOLO OBB labels from a file."""
        if not self._project or not self._project.current_image:
            QMessageBox.warning(self, "Import", "No image loaded")
            return
        
        image = self._project.current_image
        
        # First try to find label file automatically
        label_file = YOLOExporter.find_label_file(image.path)
        
        if label_file:
            reply = QMessageBox.question(
                self, "Import YOLO OBB Labels",
                f"Found label file:\n{label_file}\n\nImport these labels as OBB?",
                QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel
            )
            if reply == QMessageBox.Cancel:
                return
            elif reply == QMessageBox.No:
                label_file = None
        
        # Browse for file if not found or user clicked No
        if not label_file:
            label_file, _ = QFileDialog.getOpenFileName(
                self, "Select YOLO OBB Label File", "", "Text Files (*.txt)"
            )
            if not label_file:
                return
        
        # Try to find a labelmap.txt / classes.txt near the label file
        labelmap_names = YOLOExporter.find_labelmap(label_file)
        
        # Use labelmap names if found, otherwise fall back to project class names
        if labelmap_names:
            class_names = labelmap_names
        else:
            class_names = [c.name for c in sorted(self._project.classes, key=lambda x: x.id)]
        
        # Import labels (now returns tuple)
        annotations, discovered_class_ids = YOLOExporter.import_obb_labels(label_file, image, class_names)
        
        if not annotations:
            QMessageBox.warning(self, "Import", "No valid OBB annotations found in file")
            return
        
        # Auto-create missing classes from discovered IDs
        classes_created = 0
        for cid in sorted(discovered_class_ids):
            if not self._project.get_class_by_id(cid):
                # Use labelmap name if available, otherwise numeric ID
                if labelmap_names and cid < len(labelmap_names):
                    name = labelmap_names[cid]
                else:
                    name = str(cid)
                cls = ClassDefinition(cid, name)
                self._project.classes.append(cls)
                classes_created += 1
        
        if classes_created > 0:
            self._project.classes.sort(key=lambda c: c.id)
            self._class_panel.set_classes(self._project.classes)
            self._properties_panel.set_classes(self._project.classes)
        
        # Add annotations to image and scene
        for ann in annotations:
            # Map class color and name from project
            project_class = self._project.get_class_by_id(ann.class_id)
            if project_class:
                ann.color = project_class.color
                ann.class_name = project_class.name
            
            image.add_annotation(ann)
            self._scene.add_obb(ann)
        
        self._annotation_panel.set_annotations(image.annotations)
        self._update_save_state(clean=False)
        
        msg = f"Imported {len(annotations)} OBB annotations"
        if classes_created > 0:
            msg += f" ({classes_created} new class(es) created)"
        if labelmap_names:
            msg += f"\nUsing label map with {len(labelmap_names)} class(es)"
        QMessageBox.information(self, "Import", msg)
    
    def _import_sam2_labels(self):
        """Import SAM 2 labels from a JSON file."""
        if not self._project or not self._project.current_image:
            QMessageBox.warning(self, "Import", "No image loaded")
            return
        
        image = self._project.current_image
        
        # First try to find label file automatically
        label_file = SAM2Exporter.find_label_file(image.path)
        
        if label_file:
            reply = QMessageBox.question(
                self, "Import SAM 2 Labels",
                f"Found label file:\n{label_file}\n\nImport these labels?",
                QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel
            )
            if reply == QMessageBox.Cancel:
                return
            elif reply == QMessageBox.No:
                label_file = None
        
        # Browse for file if not found or user clicked No
        if not label_file:
            label_file, _ = QFileDialog.getOpenFileName(
                self, "Select SAM 2 Label File", "", "JSON Files (*.json)"
            )
            if not label_file:
                return
        
        # Get class names from project
        class_names = [c.name for c in sorted(self._project.classes, key=lambda x: x.id)]
        
        # Import labels
        annotations = SAM2Exporter.import_labels(label_file, image, class_names)
        
        if not annotations:
            QMessageBox.warning(self, "Import", "No valid annotations found in file")
            return
        
        # Add annotations to image and scene
        for ann in annotations:
            # Map class color from project
            project_class = self._project.get_class_by_id(ann.class_id)
            if project_class:
                ann.color = project_class.color
                ann.class_name = project_class.name
            
            image.add_annotation(ann)
            self._scene.add_polygon(ann)
        
        self._annotation_panel.set_annotations(image.annotations)
        self._update_save_state(clean=False)
        QMessageBox.information(self, "Import", f"Imported {len(annotations)} annotations")
    
    # SAM
    def _load_sam_model(self):
        """Load SAM model checkpoint."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Select SAM Checkpoint", "", "Model Files (*.pth *.pt)"
        )
        if path:
            self._sam_settings.checkpoint_path = path
            self._sam_service = SamService(self._sam_settings)
            
            if self._sam_service.load_model():
                self._sam_manager = SamInferenceManager(self._sam_service, self)
                self._sam_manager.result_ready.connect(self._on_sam_result)
                self._sam_manager.status_changed.connect(self._update_sam_status)
                
                # Connect to smart polygon tool
                smart_tool = self._tools[ToolType.SMART_POLYGON]
                smart_tool.inference_requested.connect(self._on_sam_requested)
                
                self._update_sam_status(self._sam_service.get_device_info())
            else:
                QMessageBox.warning(self, "SAM", "Failed to load SAM model")
    
    # Settings keys are "<prefix>/<field>", one prefix per settings dataclass
    _SAM_SETTINGS_PREFIXES = (("sam2", "_sam_settings"), ("sam3", "_sam3_text_settings"))

    def _restore_sam_settings(self):
        """Load saved SAM 2 / SAM 3 settings over the defaults."""
        for prefix, attr in self._SAM_SETTINGS_PREFIXES:
            settings = getattr(self, attr)
            for f in fields(settings):
                key = f"{prefix}/{f.name}"
                if not self._settings.contains(key):
                    continue
                default = getattr(settings, f.name)
                try:
                    setattr(settings, f.name, self._settings.value(key, default, type=type(default)))
                except (TypeError, ValueError):
                    pass  # Keep the default for unreadable values

    def _save_sam_settings(self):
        for prefix, attr in self._SAM_SETTINGS_PREFIXES:
            settings = getattr(self, attr)
            for f in fields(settings):
                self._settings.setValue(f"{prefix}/{f.name}", getattr(settings, f.name))

    def _show_sam_settings(self):
        """Show SAM settings dialog (SAM 2 and SAM 3 sections)."""
        model_keys = lambda s, names: tuple(getattr(s, n) for n in names)
        sam2_model_fields = ("checkpoint_path", "sam2_model_cfg", "model_type", "device")
        sam3_model_fields = ("checkpoint_path", "device", "half")
        old_sam2 = model_keys(self._sam_settings, sam2_model_fields)
        old_sam3 = model_keys(self._sam3_text_settings, sam3_model_fields)

        dialog = SamSettingsDialog(self._sam_settings, self._sam3_text_settings, self)
        if not dialog.exec():
            return
        self._save_sam_settings()

        # SAM 2: services share the settings object, so post-processing changes
        # apply right away; only a different model needs a reload.
        sam2_changed = model_keys(self._sam_settings, sam2_model_fields) != old_sam2
        if self._sam_settings.checkpoint_path and (sam2_changed or not self._sam_service.is_loaded):
            self._reload_sam_model()

        # SAM 3: drop loaded models when the model changed; they reload on next use
        if model_keys(self._sam3_text_settings, sam3_model_fields) != old_sam3:
            self._sam3_text_service.unload_model()
            if self._sam3_interactive_service:
                self._sam3_interactive_service.unload_model()
                self._sam3_interactive_service = None
            if self._current_tool is self._tools[ToolType.SAM3_INTERACTIVE]:
                self._ensure_sam3_interactive_loaded()
        elif self._sam3_interactive_service:
            self._sync_sam3_interactive_settings(self._sam3_interactive_service.settings)

    def _load_sam2_service(self) -> bool:
        """Load the SAM 2 model from the current settings."""
        self._sam_service = SamService(self._sam_settings)

        self._update_sam_status("Loading SAM 2 model...")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        QApplication.processEvents()
        try:
            loaded = self._sam_service.load_model()
        finally:
            QApplication.restoreOverrideCursor()

        if not loaded:
            self._sam_manager = None
            self._update_sam_status("SAM 2 load failed")
            return False

        self._sam_manager = SamInferenceManager(self._sam_service, self)
        self._sam_manager.result_ready.connect(self._on_sam_result)
        self._sam_manager.status_changed.connect(self._update_sam_status)
        self._update_sam_status(self._sam_service.get_device_info())
        return True

    def _reload_sam_model(self):
        """Reload SAM model with current settings."""
        if self._load_sam2_service():
            QMessageBox.information(self, "SAM", "SAM 2 model loaded successfully!")
        else:
            QMessageBox.warning(self, "SAM", "Failed to load SAM 2 model. Check console for details.")

    def _on_sam_requested(self, prompt):
        """Handle SAM inference request from tool."""
        if not self._project or not self._project.current_image:
            return

        if not self._sam_manager:
            # Load the checkpoint saved in SAM Settings on first use
            if not self._sam_settings.checkpoint_path:
                self._update_status("SAM 2 not configured. Choose a checkpoint in SAM → SAM Settings")
                return
            if not self._load_sam2_service():
                QMessageBox.warning(self, "SAM", "Failed to load SAM 2 model. Check console for details.")
                return
        
        # Capture the session ID before making the request
        smart_tool = self._tools[ToolType.SMART_POLYGON]
        self._pending_sam_session = smart_tool.get_current_session()
        
        self._sam_manager.request_inference(
            self._project.current_image.path,
            prompt.positive_points,
            prompt.negative_points,
            prompt.box,
        )
    
    def _on_sam_result(self, result):
        """Handle SAM inference result."""
        smart_tool = self._tools[ToolType.SMART_POLYGON]
        if result.success and result.polygons:
            # Pass the session ID to filter stale results
            session_id = getattr(self, '_pending_sam_session', -1)
            smart_tool.set_mask_candidates(result.polygons, session_id, result.pixel_areas)
    
    def _update_sam_status(self, status: str):
        """Update SAM status in status bar."""
        self._sam_label.setText(f"SAM: {status}")

    # SAM3 point/box prompts
    def _ensure_sam3_interactive_loaded(self) -> bool:
        """Load the interactive SAM3 model (point/box prompts) if it isn't loaded yet."""
        checkpoint = self._sam3_text_settings.checkpoint_path
        service = self._sam3_interactive_service
        if service and service.is_loaded and service.settings.checkpoint_path == checkpoint:
            return True

        settings = SamSettings(checkpoint_path=checkpoint, device=self._sam3_text_settings.device)
        self._sync_sam3_interactive_settings(settings)
        service = SamService(settings)

        self._update_sam_status("Loading SAM3 point/box model...")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        QApplication.processEvents()
        try:
            loaded = service.load_model()
        finally:
            QApplication.restoreOverrideCursor()

        if not loaded:
            self._update_sam_status("SAM3 load failed")
            self._sam3_panel.set_status(f"Failed to load SAM3 from {checkpoint}", is_error=True)
            QMessageBox.warning(
                self, "SAM3",
                "Failed to load the SAM3 model for point/box prompts.\n\n"
                f"Make sure the checkpoint exists at:\n{checkpoint}\n\n"
                "Check the console for details."
            )
            return False

        self._sam3_interactive_service = service
        self._sam3_interactive_manager = SamInferenceManager(service, self)
        self._sam3_interactive_manager.result_ready.connect(self._on_sam3_interactive_result)
        self._sam3_interactive_manager.status_changed.connect(self._update_sam_status)
        self._update_sam_status(service.get_device_info())
        return True

    def _sync_sam3_interactive_settings(self, target: SamSettings):
        """Copy the SAM 3 post-processing settings to the point/box service settings."""
        source = self._sam3_text_settings
        for name in ("mask_threshold", "min_area", "simplification_epsilon",
                     "max_vertices", "top_k_candidates"):
            setattr(target, name, getattr(source, name))

    def _on_sam3_interactive_requested(self, prompt):
        """Handle a point/box inference request from the SAM3 tool."""
        if not self._project or not self._project.current_image:
            return

        if not self._ensure_sam3_interactive_loaded():
            return

        sam3_tool = self._tools[ToolType.SAM3_INTERACTIVE]
        self._pending_sam3_session = sam3_tool.get_current_session()

        self._sam3_interactive_manager.request_inference(
            self._project.current_image.path,
            prompt.positive_points,
            prompt.negative_points,
            prompt.box,
        )

    def _on_sam3_interactive_result(self, result):
        """Handle a point/box inference result for the SAM3 tool."""
        if result.success and result.polygons:
            session_id = getattr(self, '_pending_sam3_session', -1)
            self._tools[ToolType.SAM3_INTERACTIVE].set_mask_candidates(
                result.polygons, session_id, result.pixel_areas
            )
    
    # SAM3 Text Segmentation
    def _show_sam3_text_dialog(self):
        """Show SAM3 text segmentation dialog."""
        if not self._project or not self._project.current_image:
            QMessageBox.warning(self, "SAM3", "Please open an image first")
            return
        
        # Load model if not loaded
        if not self._sam3_text_service.is_loaded:
            self._update_sam_status("Loading SAM3 model...")
            if not self._sam3_text_service.load_model():
                QMessageBox.warning(
                    self, "SAM3", 
                    "Failed to load SAM3 model.\n\n"
                    "Make sure the checkpoint exists at:\n"
                    f"{self._sam3_text_settings.checkpoint_path}\n\n"
                    "And that you have ultralytics installed with SAM3 support."
                )
                self._update_sam_status("SAM3 load failed")
                return
            
            # Setup inference manager
            self._sam3_text_manager = Sam3TextInferenceManager(self._sam3_text_service, self)
            self._sam3_text_manager.result_ready.connect(self._on_sam3_text_result)
            self._sam3_text_manager.status_changed.connect(self._update_sam_status)
            self._update_sam_status(self._sam3_text_service.get_device_info())
        
        # Create and show dialog
        from .widgets.sam3_text_dialog import Sam3TextDialog
        self._sam3_text_dialog = Sam3TextDialog(self)
        self._sam3_text_dialog.inference_requested.connect(self._on_sam3_text_requested)
        self._sam3_text_dialog.exec()
    
    def _on_sam3_text_requested(self, text_prompts: list, confidence: float):
        """Handle SAM3 text inference request from dialog."""
        if not self._project or not self._project.current_image:
            return
        
        if not self._sam3_text_manager:
            if self._sam3_text_dialog:
                self._sam3_text_dialog.on_inference_complete(False, "SAM3 not initialized")
            return
        
        # Update confidence in settings
        self._sam3_text_settings.confidence = confidence
        
        # Request inference
        self._sam3_text_manager.request_inference(
            self._project.current_image.path,
            text_prompts,
        )
    
    def _on_sam3_text_result(self, result):
        """Handle SAM3 text inference result."""
        if not self._project or not self._project.current_image:
            if self._sam3_text_dialog:
                self._sam3_text_dialog.on_inference_complete(False, "No image loaded")
            self._sam3_panel.set_predicting(False)
            self._sam3_panel.set_status("No image loaded", is_error=True)
            return
        
        if not result.success:
            if self._sam3_text_dialog:
                self._sam3_text_dialog.on_inference_complete(False, result.error)
            self._sam3_panel.set_predicting(False)
            self._sam3_panel.set_status(result.error, is_error=True)
            return
        
        if not result.polygons:
            if self._sam3_text_dialog:
                self._sam3_text_dialog.on_inference_complete(False, "No objects found")
            self._sam3_panel.set_predicting(False)
            self._sam3_panel.set_status("No objects found matching prompt", is_error=True)
            return
        
        # Create annotations from polygons
        image = self._project.current_image
        annotations_created = 0
        
        # Get current class from class panel
        current_class = self._class_panel.get_selected_class()
        
        for i, polygon_points in enumerate(result.polygons):
            if len(polygon_points) < 3:
                continue
            
            # Create polygon annotation as PROPOSAL
            annotation = PolygonAnnotation(
                points=polygon_points,
                class_id=current_class.id if current_class else 0,
                class_name=current_class.name if current_class else result.labels[i] if i < len(result.labels) else "object",
                color=current_class.color if current_class else "#00FF00",
                source=AnnotationSource.SAM,
                label_status=LabelStatus.PROPOSED,  # Mark as proposal
                mask_area=result.pixel_areas[i] if i < len(result.pixel_areas) else None,
            )
            
            # Add annotation using command for undo support
            cmd = CreatePolygonCommand(annotation, self._handle_command)
            self._undo_stack.push(cmd)
            annotations_created += 1
        
        if self._sam3_text_dialog:
            self._sam3_text_dialog.on_inference_complete(True)
        
        # Update panel status
        self._sam3_panel.set_predicting(False)
        self._sam3_panel.set_status(f"Created {annotations_created} proposals")
        self._sam3_panel.set_proposal_count(annotations_created)
        
        self._update_status(f"Created {annotations_created} SAM3 proposals - Accept or reject in SAM3 panel")
    
    def _on_sam3_panel_predict(self, text_prompts: list, confidence: float):
        """Handle SAM3 prediction request from the panel dock widget."""
        if not self._project or not self._project.current_image:
            self._sam3_panel.set_status("Please open an image first", is_error=True)
            self._sam3_panel.set_predicting(False)
            return
        
        # Load model if not loaded
        if not self._sam3_text_service.is_loaded:
            self._sam3_panel.set_status("Loading SAM3 model...")
            self._sam3_panel.set_predicting(True)
            
            if not self._sam3_text_service.load_model():
                self._sam3_panel.set_predicting(False)
                self._sam3_panel.set_status(
                    f"Failed to load model from {self._sam3_text_settings.checkpoint_path}",
                    is_error=True
                )
                return
            
            # Setup inference manager
            self._sam3_text_manager = Sam3TextInferenceManager(self._sam3_text_service, self)
            self._sam3_text_manager.result_ready.connect(self._on_sam3_text_result)
            self._sam3_text_manager.status_changed.connect(self._update_sam_status)
            self._update_sam_status(self._sam3_text_service.get_device_info())
        
        # Update panel state
        self._sam3_panel.set_predicting(True)
        self._sam3_panel.set_status(f"Segmenting: {', '.join(text_prompts)}")
        
        # Update confidence in settings
        self._sam3_text_settings.confidence = confidence
        
        # Request inference
        self._sam3_text_manager.request_inference(
            self._project.current_image.path,
            text_prompts,
        )

    # UI updates
    def _update_ui(self):
        """Update all UI elements."""
        if self._project:
            self._class_panel.set_classes(self._project.classes)
            self._properties_panel.set_classes(self._project.classes)
            self._update_image_label()
            self._update_title()
            
            if self._project.classes:
                cls = self._project.classes[0]
                self._on_class_selected(cls.id, cls.name, cls.color)
        self._on_project_changed_features()
    
    def _update_title(self):
        """Update window title with project name."""
        if self._project and self._project.name:
            self.setWindowTitle(f"Image Annotator — {self._project.name}")
        else:
            self.setWindowTitle("Image Annotator")
    
    def _update_image_label(self):
        """Update image info in status bar."""
        if self._project and self._project.current_image:
            idx = self._project.current_image_index + 1
            total = len(self._project.images)
            name = self._project.current_image.filename
            self._image_label.setText(f"{idx}/{total}: {name}")
            self._canvas.set_navigation_state(idx > 1, idx < total)
        else:
            self._image_label.setText("No image")
            self._canvas.set_navigation_state(False, False)
    
    def _update_save_state(self, clean: bool):
        """Update save state indicator."""
        if clean:
            self._save_label.setStyleSheet("color: green;")
            self._save_label.setToolTip("All changes saved")
        else:
            self._save_label.setStyleSheet("color: orange;")
            self._save_label.setToolTip("Unsaved changes")
            self._schedule_images_refresh()  # Labels changed: statuses may have too
    
    def _update_status(self, message: str):
        """Update status bar message."""
        self._status_bar.showMessage(message, 3000)
    
    @Slot(float)
    def _on_zoom_changed(self, zoom: float):
        """Handle zoom level change."""
        self._zoom_label.setText(f"{zoom:.0f}%")
    
    # YOLO Prediction
    def _predict_with_yolo(self):
        """Run YOLO prediction on current image."""
        if not self._project or not self._project.current_image:
            QMessageBox.warning(self, "YOLO", "No image loaded")
            return
        
        # Get settings from panel
        settings = self._yolo_panel.get_settings()
        if not settings.weights_path:
            QMessageBox.warning(self, "YOLO", "No YOLO weights configured. Set weights in the YOLO panel.")
            return
        
        # Update service settings
        self._yolo_settings = settings
        self._yolo_service = YoloService(self._yolo_settings)
        
        # Create inference manager if needed
        if self._yolo_manager is None:
            self._yolo_manager = YoloInferenceManager(self._yolo_service, self)
            self._yolo_manager.result_ready.connect(self._on_yolo_result)
            self._yolo_manager.status_changed.connect(self._update_status)
            self._yolo_manager.prediction_started.connect(lambda: self._yolo_panel.set_predicting(True))
            self._yolo_manager.prediction_finished.connect(lambda: self._yolo_panel.set_predicting(False))
        else:
            self._yolo_manager.yolo_service = self._yolo_service
        
        # Request inference
        self._yolo_manager.request_inference(self._project.current_image.path)
    
    def _on_yolo_result(self, result):
        """Handle YOLO inference result."""
        if not result.success or not result.result:
            return
        
        if not self._project or not self._project.current_image:
            return
        
        image = self._project.current_image
        yolo_result = result.result
        
        # Convert predictions to proposed annotations
        for pred in yolo_result.predictions:
            # Map model class to project class
            project_class = self._map_yolo_class(pred.class_id, pred.class_name)

            if pred.keypoints is not None:
                # Pose model: a keypoint instance
                x, y, w, h = pred.bbox
                ann = KeypointAnnotation(
                    class_id=project_class[0],
                    class_name=project_class[1],
                    color=project_class[2],
                    source=AnnotationSource.YOLO,
                    label_status=LabelStatus.PROPOSED,
                    confidence=pred.confidence,
                    model_name=yolo_result.model_name,
                    weights_hash=yolo_result.weights_hash,
                    inference_settings=yolo_result.inference_settings,
                    x=x, y=y, width=w, height=h, auto_box=False,
                    keypoints=[Keypoint(*k) for k in pred.keypoints],
                )
                self._fit_instance_to_schema(ann, self._yolo_service.keypoint_names.get(pred.class_id))
                image.add_annotation(ann)
                self._scene.add_bbox(ann)

            elif pred.polygon and self._yolo_settings.output_type in ("polygon", "both"):
                # Create polygon annotation
                ann = PolygonAnnotation(
                    class_id=project_class[0],
                    class_name=project_class[1],
                    color=project_class[2],
                    source=AnnotationSource.YOLO,
                    label_status=LabelStatus.PROPOSED,
                    confidence=pred.confidence,
                    model_name=yolo_result.model_name,
                    weights_hash=yolo_result.weights_hash,
                    inference_settings=yolo_result.inference_settings,
                    points=pred.polygon,
                )
                image.add_annotation(ann)
                self._scene.add_polygon(ann)
            
            elif self._yolo_settings.output_type in ("bbox", "both"):
                # Create bbox annotation
                ann = BBoxAnnotation(
                    class_id=project_class[0],
                    class_name=project_class[1],
                    color=project_class[2],
                    source=AnnotationSource.YOLO,
                    label_status=LabelStatus.PROPOSED,
                    confidence=pred.confidence,
                    model_name=yolo_result.model_name,
                    weights_hash=yolo_result.weights_hash,
                    inference_settings=yolo_result.inference_settings,
                    x=pred.bbox[0],
                    y=pred.bbox[1],
                    width=pred.bbox[2],
                    height=pred.bbox[3],
                )
                image.add_annotation(ann)
                self._scene.add_bbox(ann)
        
        self._annotation_panel.set_annotations(image.annotations)
        self._update_save_state(clean=False)
        self._update_status(f"YOLO: {len(yolo_result.predictions)} predictions added as proposals")
    
    def _map_yolo_class(self, model_class_id: int, model_class_name: str):
        """Map YOLO model class to project class.
        
        If a matching class (by name) exists in the project, use it.
        Otherwise, auto-create a new class using the model's numerical
        class ID as the label name so the user can update it later.
        """
        if not self._project:
            return (model_class_id, model_class_name, "#FF6B6B")
        
        # Try to find matching project class by name (case-insensitive)
        for cls in self._project.classes:
            if cls.name.lower() == model_class_name.lower():
                return (cls.id, cls.name, cls.color)
        
        # Try to find matching project class by numeric label (e.g. "0", "1")
        label_str = str(model_class_id)
        for cls in self._project.classes:
            if cls.name == label_str:
                return (cls.id, cls.name, cls.color)
        
        # No match found — auto-create a new class with the numeric ID as label
        # Find a free class ID in the project
        existing_ids = {c.id for c in self._project.classes}
        new_id = model_class_id
        while new_id in existing_ids:
            new_id = max(existing_ids) + 1 if existing_ids else 0
        
        new_class = ClassDefinition(new_id, label_str)
        self._project.classes.append(new_class)
        
        # Sort classes by ID for consistency
        self._project.classes.sort(key=lambda c: c.id)
        
        # Update UI panels
        self._class_panel.set_classes(self._project.classes)
        self._properties_panel.set_classes(self._project.classes)
        
        print(f"[YOLO] Auto-created class: id={new_id}, name='{label_str}' "
              f"(model class: {model_class_id} '{model_class_name}')")
        
        return (new_id, label_str, new_class.color)
    
    def _on_yolo_settings_changed(self, settings):
        """Handle YOLO settings change from panel."""
        self._yolo_settings = settings
    
    def _accept_all_proposals(self):
        """Accept all proposed annotations."""
        if not self._project or not self._project.current_image:
            return
        
        proposals = [a for a in self._project.current_image.annotations if a.is_proposed]
        if not proposals:
            return
        
        cmd = AcceptAllProposalsCommand(proposals, self._handle_proposal_command)
        self._undo_stack.push(cmd)
    
    def _reject_all_proposals(self):
        """Reject all proposed annotations."""
        if not self._project or not self._project.current_image:
            return
        
        proposals = [a for a in self._project.current_image.annotations if a.is_proposed]
        if not proposals:
            return
        
        cmd = RejectAllProposalsCommand(proposals, self._handle_proposal_command)
        self._undo_stack.push(cmd)
    
    def _handle_proposal_command(self, action: str, *args):
        """Handle proposal accept/reject commands."""
        if not self._project or not self._project.current_image:
            return
        
        image = self._project.current_image
        
        if action in ("accept_proposal", "unaccept_proposal"):
            ann = image.get_annotation(args[0])
            if ann:
                ann.label_status = (LabelStatus.ACCEPTED if action == "accept_proposal"
                                    else LabelStatus.PROPOSED)
                image.dirty = True
                # Re-add so the item switches between the dashed proposal and solid label style
                self._scene_remove(ann)
                self._scene_add(ann)

        elif action == "reject_proposal":
            ann = args[0]
            image.remove_annotation(ann.id)
            self._scene_remove(ann)

        elif action == "restore_proposal":
            ann = args[0]
            image.add_annotation(ann)
            self._scene_add(ann)
        
        self._annotation_panel.set_annotations(image.annotations)
        self._update_save_state(clean=False)
        
        # Update SAM3 panel proposal count
        proposal_count = sum(1 for a in image.annotations if a.is_proposed)
        self._sam3_panel.set_proposal_count(proposal_count)
    
    # Event overrides
    def closeEvent(self, event: QCloseEvent):
        """Handle window close."""
        if not self._confirm_discard():
            event.ignore()
            return
        
        self._autosave_timer.stop()
        self._save_state()
        event.accept()
    
    def keyPressEvent(self, event):
        """Forward key events to active tool."""
        if self._current_tool:
            self._current_tool.key_press(event)
        super().keyPressEvent(event)
    
    def keyReleaseEvent(self, event):
        """Forward key events to active tool."""
        if self._current_tool:
            self._current_tool.key_release(event)
        super().keyReleaseEvent(event)
    
    def _show_data_generator(self):
        """Show the data generation dialog."""
        dialog = DataGeneratorDialog(self)
        dialog.exec()

    def _show_plot_dialog(self):
        """Plot labels on images and optionally save the annotated images."""
        from .widgets.plot_dialog import PlotDialog
        dialog = PlotDialog(self._project, self)
        dialog.exec()

