# Multimodal Image Labeling Tool

A professional desktop image annotation tool built with PySide6, featuring manual polygon tools, SAM/SAM3 integration, and YOLO auto-labeling for AI-assisted annotation.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![PySide6](https://img.shields.io/badge/PySide6-6.6+-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## Features

### Annotation Tools
- **Select Tool** (V) — Select, edit, and move annotations with vertex editing
- **Pan Tool** (H) — Navigate the canvas
- **Polygon Tool** (P) — Create manual polygon annotations
- **Smart (SAM 2)** (S) — AI-assisted annotation using SAM point/box prompts
- **Smart (SAM 3)** (Shift+S) — The same point/box workflow, powered by SAM3
- **BBox Tool** (B) — Create bounding box annotations
- **OBB Tool** (O) — Create oriented bounding box annotations

### SAM2 Integration (Point/Box Prompts)
- Automatic SAM model type detection (vit_h, vit_l, vit_b)
- Positive/negative click prompts
- Box prompts (drag a rectangle), combinable with clicks to refine the same object
- Multiple mask candidate selection
- Auto-accept on tool switch or image change
- Configurable mask-to-polygon conversion (threshold, min area, simplification epsilon, max vertices, top-K candidates)

### SAM3 Text, Point and Box Prompts
- **Text-based segmentation** — Describe objects to segment (e.g., "person", "car")
- **Point/box segmentation** — Click or draw a box to segment a single object (SAM3 tool, Shift+S)
- Uses Ultralytics SAM3SemanticPredictor (text) and SAM3Predictor (points/boxes)
- SAM3 dock panel alongside Annotations, Properties, YOLO
- Proposal workflow with accept/reject buttons (with undo/redo support)
- Confidence threshold control
- Comma-separated prompts for multiple object types

### YOLO Auto-Labeling
- Load YOLO models for automatic detection/segmentation
- Fine-grained polygon generation (configurable vertex count)
- Prediction on current image
- Proposed annotation visualization (dashed outlines)
- Accept/reject individual or all proposals (with undo/redo support)
- Automatic class mapping from model classes to project classes by name

### Vertex Editing (All Annotation Types)
- **Polygons** — Drag vertices to reshape, double-click edge to add vertex, right-click vertex to remove (min 3 vertices enforced)
- **Bounding Boxes** — Drag corner handles to resize with automatic normalization (width/height always positive)
- **Oriented Bounding Boxes** — Drag any of the 4 corner points to reshape

### Plot Labeled Images
- Draw polygon, bounding box and oriented box labels on images and browse them in the app
- Accessible via **Plot → Plot Labeled Images** (Ctrl+Shift+P)
- Reads YOLO `.txt` (detection, segmentation, OBB) and SAM 2 `.json` labels, or the open project's annotations
- Class names from `labelmap.txt` / `classes.txt`, adjustable line width and fill opacity
- Width and height lines (in pixels) drawn across each object's center
- Save the current or all annotated images to a folder (originals are never overwritten)
- Export a measurements CSV: one row per object with the image file name as id, pixel area, width and height

### Data Generation
- Generate spot analysis data from annotated images and YOLO labels
- Accessible via **Data → Data Generation** menu
- **Grayscale analysis** — Per-spot and background grayscale intensity, contrast, and normalized difference
- **GLCM texture analysis** — Contrast, correlation, energy, dissimilarity, and homogeneity features
- Outputs **spotwise CSV** (per-spot metrics) and **global CSV** (aggregated per-sample)
- Background threaded processing with progress bar and cancel support

### Save & Load Work
- **Save Work** (Ctrl+S) — Save your project as a `.json` file named after your project
- **Save Work As** (Ctrl+Shift+S) — Save to a new file location
- **Load Work** (Ctrl+O) — Load a previously saved `.json` project file
- **Atomic writes** — Uses temp file + rename pattern to prevent data corruption on crash
- **Automatic backups** — Previous save is preserved as `.backup` before overwriting
- **Autosave** — Configurable interval (default 60s) with dedicated `.autosave` file
- **Crash recovery** — Detects autosave files on startup and offers to recover unsaved changes
- **Session persistence** — Window geometry, dock layout, and last opened project are restored between sessions

### Import/Export Formats

| Format | Import | Export |
|--------|--------|--------|
| YOLO Detection | ✓ | ✓ |
| YOLO Segmentation | ✓ | ✓ |
| YOLO OBB | ✓ | ✓ |
| COCO JSON | ✓ | ✓ |
| SAM 2 (RLE masks) | ✓ | ✓ |

#### Import Intelligence
- **Label auto-discovery** — Automatically searches for matching label files in the same directory, `../labels/`, `./labels/`, or a custom path
- **Auto-class creation** — Missing class IDs found during import are automatically created as `class_N` definitions
- **Confidence stripping** — YOLO import handles prediction output files with trailing confidence values
- **YOLO `data.yaml` generation** — Exports include a ready-to-use `data.yaml` for YOLO training

### Class Management
- Custom class definitions with configurable colors and optional hotkeys
- **Search/filter** — Quickly find classes by name with the search box
- **Rename classes** — Double-click to rename; changes propagate across all annotations in all images
- **Change color** — Right-click → Change Color; updates all annotations using that class
- **Class reassignment** — Click a class while an annotation is selected to reassign its label
- **Class-wise counts** — Summary of annotation counts per class displayed in the Annotations panel
- **Orphaned class cleanup** — Classes with no remaining annotations are automatically removed after deletions
- **Delete class** — Removes the class and optionally all annotations using it (with confirmation)
- Default "spot" class with a 15-color palette for auto-assignment

### UI Features
- Dark theme with modern aesthetics
- Smooth zoom/pan with cursor-anchored zooming
- Annotation visibility (👁) and lock (🔒) toggles per annotation
- **Show All / Hide All** buttons for bulk visibility control
- Undo/redo support for all operations (create, delete, accept/reject proposals, bulk actions)
- **Rearrangeable dock panels** — Classes, Annotations, Properties, YOLO, and SAM3 panels; movable, floatable, closable, and nestable
- Tabbed dock panels with Annotations active by default
- **Properties panel** — View/edit type, class, source, confidence, area, vertex count, and notes for selected annotations
- **Annotation notes** — Free-text notes field per annotation
- **Status bar** — Current image index/total, zoom level, save state indicator (green ● = saved, orange ● = unsaved), and SAM device info
- **Window title** — Shows current project name
- Toggle dock panel visibility from the View menu

## Installation

### Basic Installation

```bash
# Clone or download the project
cd image-annotator

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install core dependencies
pip install -r requirements.txt
```

### SAM2 Setup (for Smart Polygon Tool)

Download a SAM checkpoint for point/box prompt segmentation:

```bash
# Download SAM checkpoint (choose one)
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
# or sam_vit_l_0b3195.pth (lighter)
# or sam_vit_b_01ec64.pth (lightest)
```

Then choose the checkpoint in the **SAM 2** tab of **SAM → SAM Settings**. Fine-tuned SAM 2 checkpoints work too; if the sam2 library can't tell the model size from the filename, either enter its config (e.g. `configs/sam2.1/sam2.1_hiera_b+.yaml`) or leave it empty to load through Ultralytics. The checkpoint is remembered between sessions and loaded on first use.

### SAM3 Setup (for Text and Point/Box Prompts)

SAM3 requires Ultralytics with SAM3 support:

```bash
# Install ultralytics (version 8.3.237+)
pip install -U ultralytics

# Install correct CLIP package (required)
pip uninstall clip -y
pip install git+https://github.com/ultralytics/CLIP.git

# Download SAM3 checkpoint from HuggingFace (requires access request)
# Place sam3.pt in the weights/ folder
```

> **Note**: You must request access to SAM3 weights at [huggingface.co/facebook/sam3](https://huggingface.co/facebook/sam3)

`weights/sam3.pt` is used by default. To use a different or fine-tuned checkpoint, choose it in the **SAM 3** tab of **SAM → SAM Settings**. The filename must contain `sam3` (e.g. `sam3_finetuned.pt`) so the right model architecture is used.

### YOLO Setup (for Auto-Labeling)

```bash
pip install ultralytics
```

### Data Generation Setup (Optional)

```bash
pip install pandas scikit-image
```

## Usage

```bash
# Run the application
python main.py
```

### Quick Start

1. **Open Image Folder**: File → Open Image Folder
2. **Select a Class**: Click in the Classes panel (or use search to filter)
3. **Choose a Tool**: Use toolbar or keyboard shortcuts
4. **Annotate**: Draw polygons, bounding boxes, or oriented bounding boxes
5. **Edit**: Select an annotation and drag vertices to adjust its shape
6. **Reassign Class**: Select an annotation, then click a different class to reassign
7. **Save Work**: File → Save Work (Ctrl+S)
8. **Load Work**: File → Load Work (Ctrl+O) to resume later
9. **Export**: File → Export → Choose format

### SAM3 Text Segmentation

1. Click the **SAM3** tab in the right dock panel
2. Enter a text prompt (e.g., "person", "car", "dog wearing collar")
3. Adjust confidence threshold if needed
4. Click **🎯 Segment Text Prompt**
5. Review proposals (shown with dashed outlines)
6. Click **✓ Accept All** or **✗ Reject All**

### SAM3 Point/Box Segmentation

1. Click **🖱 Point / Box Tool** in the SAM3 panel, the **Smart (SAM 3)** toolbar button, or press **Shift+S** (the model loads on first use)
2. Drag a box around an object and/or click points on it — same controls as the Smart Polygon Tool
3. Press **Enter** to accept the mask as a polygon

### Plot Labeled Images

1. Open **Plot → Plot Labeled Images** (Ctrl+Shift+P)
2. Choose **Images + label files** and pick an images **Folder...** or individual **Files...**, or choose **Current project's annotations**
3. Optionally set the **Labels folder** and **Class names** file; otherwise labels are looked up next to the images, in `../labels/` or `labels/`, and class names in a nearby `labelmap.txt` / `classes.txt`
4. Click **Load & Plot**, then browse with the list or **Previous / Next** (scroll to zoom, double-click to fit)
5. Click **Save Current...** or **Save All...** to write the annotated images (same format as the source, PNG or JPG)
6. Click **Export CSV...** to save the measurements of every object:

| Column | Meaning |
|--------|---------|
| `image` | Image file name (the id) |
| `object` | Object number within the image |
| `class_id`, `class_name`, `type` | Class and shape type (`polygon`, `bbox`, `obb`) |
| `area_px` | Area in pixels: exact mask pixel count for SAM masks (`area_source` = `mask`), otherwise pixels inside the outline (`outline`) |
| `width_px`, `height_px` | Horizontal and vertical extent of the object in pixels, as drawn on the images |

### Data Generation

1. Open **Data → Data Generation**
2. Select an **Images Directory** containing your annotated images
3. Select a **Labels Directory** containing YOLO segmentation label files
4. Choose an **Output Directory** for the generated CSV files
5. Click **Generate Data** — progress is tracked in the dialog
6. Outputs: `spotwise_data.csv` (per-spot metrics) and `global_data.csv` (aggregated per-sample)

## Keyboard Shortcuts

| Action | Shortcut |
|--------|----------|
| Select Tool | V |
| Pan Tool | H |
| Polygon Tool | P |
| Smart Polygon | S |
| SAM3 Point/Box Tool | Shift+S |
| BBox Tool | B |
| OBB Tool | O |
| Save Work | Ctrl+S |
| Load Work | Ctrl+O |
| Save Work As | Ctrl+Shift+S |
| Next Image | → or D |
| Previous Image | ← or A |
| Fit View | F |
| Reset Zoom | 0 |
| Zoom In | + |
| Zoom Out | - |
| Undo | Ctrl+Z |
| Redo | Ctrl+Y |
| Delete Selected | Delete |
| Delete All | Ctrl+Shift+Delete |
| Plot Labeled Images | Ctrl+Shift+P |

## Tool Guides

### Select Tool (V)

| Action | How to |
|--------|--------|
| Select annotation | Click on it |
| Move polygon vertex | Drag vertex handle |
| Resize BBox | Drag corner handle |
| Reshape OBB | Drag corner point |
| Add vertex (polygon) | Double-click on edge |
| Remove vertex (polygon) | Right-click on vertex |
| Reassign class | Select annotation, click different class |
| Deselect | Click empty area or Escape |

### Smart Polygon Tool (S) and SAM3 Point/Box Tool (Shift+S)

| Action | How to |
|--------|--------|
| Box prompt | Drag a rectangle (starts a new object) |
| Positive prompt | Left-click on object (refines the current box; otherwise starts a new object) |
| Refine with a positive point | Shift+click |
| Negative prompt | Right-click on background |
| Undo last prompt | Backspace |
| Cycle candidates | Tab |
| Accept mask | Enter |
| Cancel | Escape |
| Auto-accept | Switch to another tool or change image |

### SAM3 Panel

| Action | How to |
|--------|--------|
| Single concept | Enter "person" |
| Multiple concepts | Enter "person, car, dog" |
| Descriptive | Enter "person wearing red" |
| Adjust sensitivity | Lower confidence = more detections |

### YOLO Panel

| Action | How to |
|--------|--------|
| Load model | Click "..." button |
| Run prediction | Click "🎯 Predict" |
| Adjust detail | Lower "Simplify" = more vertices |
| Set max vertices | Increase "Max Verts" for finer polygons |
| Accept proposals | Click "✓ Accept All" |
| Reject proposals | Click "✗ Reject All" |

## Requirements

### Core Dependencies
- Python 3.9+
- PySide6 6.6+
- NumPy 1.24+
- OpenCV 4.8+
- Pillow 10.0+

### For SAM2 (Smart Polygon Tool)
- PyTorch 2.0+
- segment-anything

### For SAM3 (Text Prompts)
- ultralytics 8.3.237+
- CLIP (Ultralytics fork)

### For YOLO (Auto-Labeling)
- ultralytics

### For Data Generation (Optional)
- pandas
- scikit-image (for GLCM texture features)

## Project Structure

```
image-annotator/
├── main.py                 # Entry point
├── requirements.txt        # Core dependencies
├── weights/                # Model checkpoints
│   └── sam3.pt            # SAM3 checkpoint
└── src/
    ├── app.py              # Application setup
    ├── main_window.py      # Main window (menus, toolbar, signals, state)
    ├── canvas/             # Canvas components
    │   ├── canvas_view.py  # Zoom/pan view with tool event forwarding
    │   ├── canvas_scene.py # Scene management, annotation rendering
    │   └── items/          # Visual items (polygon, bbox, OBB, vertex handles)
    ├── tools/              # Annotation tools (select, pan, polygon, smart, bbox, obb)
    ├── models/             # Data models (Project, ImageEntry, Annotation types, ClassDefinition)
    ├── widgets/            # UI panels
    │   ├── class_panel.py          # Class list with search, colors, hotkeys
    │   ├── annotation_panel.py     # Annotation tree with visibility/lock
    │   ├── properties_panel.py     # Annotation detail editor
    │   ├── yolo_panel.py           # YOLO prediction controls
    │   ├── sam3_panel.py           # SAM3 text prompt dock panel
    │   ├── sam3_text_dialog.py     # SAM3 standalone dialog
    │   ├── sam_settings_dialog.py  # SAM2 configuration
    │   └── data_generator_dialog.py # Data generation UI
    ├── io/                 # Import/Export (YOLO, COCO, SAM2)
    │   ├── project_io.py   # Save/load with atomic writes and crash recovery
    │   └── exporters.py    # Format-specific importers and exporters
    ├── sam/                # SAM2 and SAM3 integration (services + workers)
    ├── yolo/               # YOLO integration (service + worker)
    ├── workers/            # Background workers (data generation)
    └── commands/           # Undo/redo commands for all annotation operations
```

## License

MIT License — See LICENSE file for details.

## Acknowledgments

- [Segment Anything (SAM/SAM3)](https://github.com/facebookresearch/segment-anything) by Meta AI
- [Ultralytics YOLO & SAM3](https://github.com/ultralytics/ultralytics)
- [PySide6](https://doc.qt.io/qtforpython-6/) by The Qt Company
