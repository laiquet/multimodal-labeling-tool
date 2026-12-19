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
- **Keypoints Tool** (K) — Place landmarks / pose keypoints in the order of the class's keypoint schema (see below)
- **Brush** (E) — Paint into or erase from a polygon's mask to fix SAM results; the outline is retraced after each stroke
- **Line Tool** (I) — Open polylines (e.g. a fish's length, a crack, a root): click points, Enter or double-click to finish
- **Point Tool** (.) — Single points (counting, landmarks without a schema)
- **Ellipse Tool** (C) — Drag an ellipse (Shift = circle); it becomes an editable polygon
- **Polygons with holes** — SAM masks keep their holes (rings, gaps) when **Keep holes** is ticked in SAM Settings; holes are drawn, measured and exported (COCO RLE, CVAT / Datumaro masks; YOLO gets one keyhole outline)
- **Shape operations** (**Edit → Shape**) — Merge overlapping shapes of the same class (Ctrl+Alt+M), Subtract overlapping shapes (Ctrl+Alt+S), Cut Out, Split Along a Line (Ctrl+Alt+X, then draw the cut), Fill Holes, Simplify and Smooth outlines; each is one undo step
- **Convert shapes** — Turn a selected mask into a box or oriented box (or a box into a polygon) via **Edit → Convert Selected Shape**
- **Copy labels from the previous image** (Ctrl+Shift+V) — for image series that barely change

### Keypoints (Landmarks / Pose)
- **Keypoint schema per class** — names and order of the keypoints, left/right mirror partners (YOLO's `flip_idx`) and skeleton lines. Define it with **Keypoints → Keypoint Schema for Class** (Ctrl+K) or right-click a class → **Keypoint Schema**. Presets: COCO Person (17 keypoints) or copy another class's schema; **Pair Left/Right by Name** finds `left_*`/`right_*` (or `l_`/`r_`) twins
- **Draw the skeleton on a real example** — the schema editor plots the class's keypoints on a labelled object (the selected one, or the most complete one in the project) over its image; click two keypoints to connect them, click a line to remove it, drag points out of each other's way. Without a labelled object yet, the keypoints are shown on a circle
- **Skeleton template** — once every keypoint sits where it belongs on that plot, the layout is saved with the schema. With the Keypoints tool, **dragging a box around an object drops the whole skeleton into it** (dragging right-to-left drops it mirrored); then drag the points that are off. **Mirror** (Keypoints panel / menu) flips an instance, swapping left/right keypoints. The COCO Person preset comes with a template
- **Instances** — each object is a box plus its keypoints, with its class and object ID; any number per image. The box follows the keypoints (with a margin) until you draw or resize it
- **Visibility** per keypoint: *visible*, *occluded* (position estimated) or *not labeled* (missing) — the COCO / YOLO values 2 / 1 / 0
- **Keypoints panel** — every keypoint of the selected instance with its position and visibility; change visibility, delete a point, or (re)place one with the next click; the next keypoint to place is marked ▶ and ringed in gold on the canvas
- **Editing** — drag points (they keep their on-screen size at any zoom, so they stay precise when zoomed in), right-click a point for visibility / move / delete, resize the box by its corners; every change can be undone (Ctrl+Z)
- **Schema changes keep your work** — renaming, reordering, adding or removing keypoints updates the existing instances (undoable); changing an instance's class keeps the keypoints with the same names
- **Convert** a box, polygon or oriented box into a keypoint instance (**Edit → Convert Selected Shape → To Keypoint Instance**), e.g. to add keypoints to YOLO detections
- **Exports**: YOLO Pose (`x y` or `x y visibility`, `kpt_shape`, `flip_idx`, `kpt_names`, train/val/test split), COCO keypoints, CVAT XML 1.1 (skeletons), Datumaro, and plain JSON / CSV (pixel coordinates, names, visibility, image size, instance and object IDs). A check runs before each export: errors (e.g. classes with different keypoint counts for YOLO) block it, warnings (points outside the image or box, instances without points, missing points in the `x y` format) are listed and double-click to the image
- **YOLO pose models** — **Data → Train → Train YOLO → Pose / keypoints** trains one; its predictions (YOLO panel or Batch Auto-Label) come back as keypoint proposals; **File → Import → YOLO Pose Labels** reads existing pose labels (point names, left/right pairs and an optional `skeleton` from data.yaml)
- **DeepLabCut labels** — **File → Import → DeepLabCut** reads a DeepLabCut project (pick its `config.yaml`, or one `CollectedData_*.csv` / `.h5`): every labelled animal becomes a keypoint instance with the bodyparts and skeleton as its schema and a box fitted around its points. Frames are matched by folder and file name (frame names repeat across videos), and their images are added to the project, so it also works with no project open
- Keypoints are drawn in **Plot Labeled Images** and checked by **Review → Check Labels** (no schema, wrong count, no / missing points, points outside the box), and they rotate with the image

### Attributes, Tags and Teamwork
- **Class attributes** (**Edit → Class Attributes**) — typed fields per class (yes/no, choice, number, text) with defaults and "required"; edited in the Properties panel, checked by Check Labels and exported (COCO, CVAT, Datumaro, JSON/CSV, measurements CSV)
- **Image tags** — Tags panel (e.g. *blurry*, *exclude*, *night*); filter the Images panel by tag; exported with the images
- **Annotator name** (**Edit → Annotator Name**) — new shapes, accepted proposals and reviewed images record who did them; Dataset Statistics shows per-annotator counts
- **Assign images** (**Review → Team → Assign Images to Annotators**) — share the images round robin or in consecutive blocks; each person filters the Images panel by *My images* and jumps with **Review → Team → Next Image Assigned to Me** (Ctrl+J)
- **Consensus** — **Review → Team → Compare Annotators → Merge B into the Project** keeps your labels, adds the other annotator's extra objects and their version of every disagreement (class or outline) as proposals named after the disagreement, and tags those images *needs-consensus*; settle them with Accept/Reject Proposals. One undo step

### View
- **Image Adjustments** panel — brightness, contrast, gamma, local contrast (CLAHE), invert, and window/level for 16-bit images; display only (exports and models see the original)
- **Minimap**, **Crosshair** (X) and **Onion skin** (Ctrl+Shift+O: the previous image overlaid faintly, for sequences)
- **View → Go To** — next unlabelled image (U), next image with proposals (J)

### SAM2 Integration (Point/Box Prompts)
- Automatic SAM model type detection (vit_h, vit_l, vit_b)
- Positive/negative click prompts
- Box prompts (drag a rectangle), combinable with clicks to refine the same object
- Multiple mask candidate selection
- Auto-accept on tool switch or image change
- Configurable mask-to-polygon conversion (threshold, min area, simplification epsilon, max vertices, top-K candidates, keep holes)
- **SAM → Propagate Selected Shape with SAM 2 Video** — tracks the selected shape through the following images with the SAM 2 video predictor (memory of earlier frames, so it survives occlusion better than box-to-box propagation); results are proposals with the same object ID. **File → Import → Video Frames** turns a video into images first

### SAM3 Text, Point and Box Prompts
- **Text-based segmentation** — Describe objects to segment (e.g., "person", "car")
- **Point/box segmentation** — Click or draw a box to segment a single object (SAM3 tool, Shift+S)
- Uses Ultralytics SAM3SemanticPredictor (text) and SAM3Predictor (points/boxes)
- SAM3 dock panel alongside Annotations, Properties, YOLO
- Proposal workflow with accept/reject buttons (with undo/redo support)
- Confidence threshold control
- Comma-separated prompts for multiple object types
- **Tiles for large images** (SAM Settings → SAM 3 → Tiles) — text prompts run on overlapping tiles plus the whole image, and objects cut by tile edges are joined: finds small objects in large images (slower)

### YOLO Auto-Labeling
- Load YOLO models for automatic detection/segmentation
- Fine-grained polygon generation (configurable vertex count)
- Prediction on current image
- Proposed annotation visualization (dashed outlines)
- Accept/reject individual or all proposals (with undo/redo support)
- Automatic class mapping from model classes to project classes by name
- **Tiles (small objects)** in the YOLO panel — predict on overlapping tiles (and optionally the whole image) and merge; **File → Export → YOLO Tiles** writes a matching tiled training set

### Batch Auto-Labelling and Review
- **Data → Auto-Label → Batch Auto-Label** runs YOLO or SAM 3 text prompts over all images (or only unlabelled ones, or from the current image on) in the background; results are proposals, never accepted automatically
- **Review → Accept Proposals & Next** (Y) / **Reject Proposals & Next** (N) mark the image reviewed and jump to the next one
- **Images panel** — every image with its status (○ to do, ◐ proposals, ● labelled, ✔ reviewed), filters, file-name search and a review progress bar. *Labelled* counts accepted labels only; when proposals are waiting, a **Review N proposals on M images →** link under the counts starts reviewing them
- **Review → Accept All Proposals in Project** accepts every proposal at once (one undo step)
- **Active learning** — sort the Images panel by *Least confident first* so the images where the model is least sure get reviewed first
- **SAM → Propagate Selected Shape to Next Images** follows an object through an image sequence with SAM (each frame is prompted with the box from the previous one) and gives it the same object ID

### Quality and Review Tools
- **Review → Check Labels** — empty images, tiny / degenerate / duplicate shapes, shapes outside the image, unknown and rare classes, unreviewed proposals; double-click to jump to a problem
- **Review → Team → Compare Annotators** — agreement between two label sets (precision, recall, F1, mean IoU, class disagreements per image), exportable to CSV
- **Review → Find Label Errors with a Model** — runs a YOLO model over the project and lists likely mistakes: objects the model finds that aren't labelled, class disagreements, outlines that differ, labels the model can't find; add the missed ones as proposals
- **Data → Explore → Find Similar Images / Near-Duplicates** — CLIP (or fast colour/layout) features; images like the current one, groups of near-duplicates, and **Tag Duplicates** to keep them out of training
- **Data → Explore → Dataset Statistics** — objects per class and type, object sizes, objects per image, per annotator and per tag (charts can be saved)
- **Exports warn about proposals** — COCO, keypoint and tile exports say how many proposals are not accepted (and are left out) before writing, and refuse a project that has only proposals
- **Undo for vertex edits** — moving, adding and removing vertices and brush strokes can be undone (Ctrl+Z)

### Measurement
- **Real-world units** — **Measure → Calibrate Scale**: drag along a known distance (e.g. a ruler) and enter its length; or **Measure → Set Scale** (mm per pixel). Saved with the project
- **Properties panel** shows area, exact pixel area, size along the image axes, length/breadth along the object and its angle, in mm when a scale is set
- **Object IDs** — **Edit → Link Object IDs from Previous Image** (Ctrl+Shift+L) gives the same object (e.g. one fish) the same ID across images; editable in the Properties panel
- **Per-image scale** — **Measure → Set Scale for This Image Only** when the camera distance changes; calibrating asks *All images* or *This image only*; scale changes can be undone
- **Measure → Export Project Measurements (CSV)** — every object of every image with its image's scale, tags, annotator and attributes; lines measure their length, points their position
- **Measure → Measurement Report (HTML)** — summary per class and growth curves of objects followed across images (object IDs), with charts, in one self-contained file

### Training
- **Data → Train → Train YOLO** — exports a train/val/test split of the accepted labels, trains an Ultralytics YOLO model (segmentation, detection, oriented boxes or pose / keypoints) in a separate process with a live log and charts, and hands the trained model to the YOLO panel for the next round of auto-labelling. *Only images marked reviewed* trains on checked labels
- **Augmentation (extend the training set)** — in Train YOLO and every export with a train/val/test split, tick *Extend the training set* and **Configure...** Roboflow-style transforms, with a live preview of augmented samples and their labels:
  - *Outputs per image* (1–50 augmented copies of each training image, besides the original); each copy draws its own random values within the ranges
  - *Geometric:* flip (horizontal / vertical), 90° rotate (clockwise, counter-clockwise, upside down), crop (random zoom in), rotation ±°, shear ±° (horizontal / vertical), mosaic (2 × 2 with other training images)
  - *Photometric:* grayscale (% of outputs), hue ±°, saturation ±%, brightness ±%, exposure ±%, blur, motion blur, noise (% of pixels), cutout
  - Presets: light, medium, top-down / microscopy (any orientation), small objects (mosaic)
  - Labels are transformed exactly (polygons with holes, boxes, oriented boxes, keypoints, lines, points) and clipped to the image; mirroring swaps left/right keypoints. Only the training split is augmented: validation and test stay real images. Copies are named `<image>_aug1...`, the settings are saved as `augmentation.json`, and the same seed gives the same dataset
- **Image classification from tags** — Train YOLO → *Classification (image tags)* trains a YOLO classifier on images carrying exactly one tag; **Data → Auto-Label → Suggest Image Tags with a Classifier** then suggests a tag for the other images, to tick and apply (one undo step)
- **Data → Auto-Label → Retrain & Propose** — the labelling loop in one step: fine-tune the model in use on the reviewed labels, then propose labels on every image that has none

### Vertex Editing (All Annotation Types)
- **Polygons** — Drag vertices to reshape, double-click edge to add vertex, right-click vertex to remove (min 3 vertices enforced)
- **Bounding Boxes** — Drag corner handles to resize with automatic normalization (width/height always positive)
- **Oriented Bounding Boxes** — Drag any of the 4 corner points to reshape

### Plot Labeled Images
- Draw polygon, bounding box and oriented box labels on images and browse them in the app
- Accessible via **Data → Explore → Plot Labeled Images** (Ctrl+Shift+P)
- Reads YOLO `.txt` (detection, segmentation, OBB) and SAM 2 `.json` labels, or the open project's annotations
- Class names from `labelmap.txt` / `classes.txt`, adjustable line width and fill opacity
- Size lines across each object's center: width/height along the image axes, or length/breadth along the object; in mm when a scale is set
- Save the current or all annotated images to a folder (originals are never overwritten)
- Export a measurements CSV: one row per object with the image file name as id, pixel area, size, length/breadth, angle, perimeter, circularity, object ID, optional mm columns and optional colour/texture (mean RGB, grey level, GLCM)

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
- **Autosave** — Configurable interval (default 60s); writes `<project>.json.autosave` next to the project only while there are unsaved changes. An image folder that was never saved autosaves to the app's data folder
- **Crash recovery** — When you open a project (or folder) whose autosave is newer than the saved file, you're offered to recover it; saving or discarding removes the autosave
- **Unsaved-changes check** — Closing or opening another project asks to save whenever anything that gets saved has changed (shapes, classes, scale...). A cancelled or failed save keeps the project open
- **Portable projects** — Image paths are stored relative to the project file (plus the absolute path as a fallback), so a folder holding the project and its images can be moved or shared
- **Tolerant loading** — A damaged annotation or image entry is skipped and reported instead of making the whole project unloadable
- **EXIF orientation** — Phone photos are shown the way they are meant to be (as SAM, YOLO and the exports read them). Projects saved by earlier versions are converted on load
- **Session persistence** — Window geometry, dock layout, last opened project and the YOLO / SAM settings (weights, confidence, IoU, tiling, text confidence) are restored between sessions
- **Logs** — `%APPDATA%/ImageAnnotator/Image Annotator/logs/annotator.log` (set `ANNOTATOR_LOG_LEVEL=DEBUG` for details)

### Import/Export Formats

| Format | Import | Export |
|--------|--------|--------|
| YOLO Detection | ✓ | ✓ |
| YOLO Segmentation | ✓ | ✓ |
| YOLO OBB | ✓ | ✓ |
| YOLO Pose (keypoints) | ✓ | ✓ |
| COCO JSON (incl. keypoints, RLE masks with holes, attributes) | ✓ | ✓ |
| SAM 2 (RLE masks) | ✓ | ✓ |
| CVAT XML 1.1 (boxes incl. rotated, polygons, polylines, points, masks, skeletons, attributes, tags) | ✓ | ✓ |
| Datumaro (boxes, polygons, polylines, points, masks, attributes) | | ✓ |
| Pascal VOC XML | ✓ | |
| LabelMe JSON (polygons, rectangles, circles, lines, points, masks, flags → tags) | ✓ | |
| Keypoints JSON / CSV | | ✓ |
| DeepLabCut (config.yaml / CollectedData CSV or H5; single- and multi-animal) | ✓ | |
| YOLO tiles (small objects) | | ✓ |
| Video frames (MP4, AVI, MOV...) | ✓ (as images) | |

Imports (**File → Import**) match labels to the open images by file name and are one undo step.

Exports contain accepted labels only; unreviewed proposals are left out.
Keypoint coordinates are image pixels with the origin at the image's top-left corner (YOLO: divided by the image size). Missing keypoints are written as `0, 0` with visibility `0` (CVAT: `outside="1"`; JSON: `null`). COCO and Datumaro skeletons use 1-based keypoint numbers, as COCO does.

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
- **Remove unused classes** — **Edit → Remove Unused Classes** removes classes no annotation uses (classes with a keypoint schema are kept). Classes are never removed automatically, so class ids stay stable between exports
- **Keypoint schema** — Right-click → Keypoint Schema; the list shows how many keypoints a class has
- **Delete class** — Removes the class and all annotations using it (with confirmation); **Undo** brings both back
- Default "object" class with a 15-color palette for auto-assignment

### UI Features
- Dark theme by default; **View → Dark Mode** switches to light (remembered)
- **File → Recent Projects** reopens the last 10 projects
- Smooth zoom/pan with cursor-anchored zooming
- Annotation visibility (👁) and lock (🔒) toggles per annotation
- **Show All / Hide All** buttons for bulk visibility control
- Undo/redo support for all operations (create, delete, vertex edits, brush strokes, conversions, object IDs, accept/reject proposals, bulk actions)
- **Rearrangeable dock panels** — Images, Classes, Annotations, Properties, Keypoints, YOLO, and SAM3 panels; movable, floatable, closable, and nestable
- Tabbed dock panels with Annotations active by default
- **Properties panel** — View/edit type, class, source, confidence, area, vertex count, and notes for selected annotations
- **Annotation notes** — Free-text notes field per annotation
- **Status bar** — Current image index/total, zoom level, save state indicator (green ● = saved, orange ● = unsaved), and SAM device info
- **Window title** — Shows current project name
- Toggle dock panel visibility from **View → Panels**; Keypoints and Image Adjustments start hidden, and **View → Panels → Reset Panel Layout** brings back the default arrangement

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

### If the app does not start or freezes

- **Recovery prompt** — if the last start crashed, froze or was closed while loading, the next start offers *Start Without Last Project* (skips reopening the last project and window layout; everything else is kept), *Reset All Settings* (backed up first) or *Try Again Normally*
- **Command line** — `python main.py --safe-mode` starts without the last project and layout; `python main.py --reset-settings` backs up and clears all settings
- **Settings backups** go to `%APPDATA%/ImageAnnotator/Image Annotator/settings-backups/` (`settings-<date>-<time>.ini`); put one back with `python -c "from src.startup_guard import restore_settings_backup; restore_settings_backup(r'<path to .ini>')"`
- **Freezes are logged** — when the window stops responding for 20 s, the log (`%APPDATA%/ImageAnnotator/Image Annotator/logs/annotator.log`) records where the app was stuck; include it when reporting the problem
- A window saved on a monitor that is no longer connected is moved back onto the main screen

## Usage

```bash
# Run the application
python main.py
```

### Batch Mode (no window)

```bash
# Annotated images + measurements CSV (mm columns, colour/texture, size along the object)
python main.py plot --images data/images --labels data/labels --out plotted --csv measurements.csv \
                    --mm-per-px 0.05 --dims object --appearance

# Label problems in a project (exit code 1 if there are errors) and dataset statistics
python main.py check project.json
python main.py stats project.json

# Forget saved settings (window layout, recent projects, SAM/YOLO paths); projects are not touched
python main.py reset-settings
```

Run `python main.py plot --help` for all options.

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

1. Open **Data → Explore → Plot Labeled Images** (Ctrl+Shift+P)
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
| `track_id` | Object ID (same object across images), if set |
| `area_px` | Area in pixels: exact mask pixel count for SAM masks (`area_source` = `mask`), otherwise pixels inside the outline (`outline`) |
| `width_px`, `height_px` | Horizontal and vertical extent of the object in pixels |
| `length_px`, `breadth_px`, `angle_deg` | Size along the object (tightest rotated rectangle) and the angle of its long side |
| `perimeter_px`, `circularity` | Outline length and roundness (1 = circle) |
| `*_mm`, `area_mm2` | The same in millimetres, when a scale is set |
| `mean_r` … `glcm_correlation` | Colour and texture inside the object, when **Colour & texture in CSV** is ticked |

### Review Workflow

1. **Data → Auto-Label → Batch Auto-Label**: pick YOLO (weights from the YOLO panel) or SAM 3 text prompts and which images to label, then **Start**
2. Click **Review Proposals**: the Images panel shows images with proposals, least confident first
3. On each image fix what's wrong (Brush, vertex edits, delete), then press **Y** to accept the rest and go on, or **N** to reject them; **M** toggles "reviewed" without changing proposals
4. **Review → Check Labels** before exporting; **Data → Train → Train YOLO** to train on the reviewed labels and use the new model for the next batch

### Keypoint Annotation and Pose Training

1. Select the class (e.g. *fish*) and press **Ctrl+K**: add the keypoints in the order you want to place them and set left/right mirror partners (or load the COCO Person preset)
2. Press **K** (Keypoints tool) and click the keypoints of one object in order — Shift+click for occluded ones, **X** to skip one that can't be seen. Optionally drag a box first; otherwise the box follows the points
3. **Enter** finishes the object; the next click starts the next one. Ctrl+click an existing instance to add to it
4. With that object selected, press **Ctrl+K** again: its keypoints are plotted on it — click pairs of keypoints to draw the skeleton, and drag any keypoint it's missing into place. Click OK: this layout is now the class's template
5. For every other object: **drag a box around it** with the Keypoints tool — the skeleton appears in the box (drag right-to-left for objects facing the other way) — then drag the points that are off; right-click a hidden one to mark it occluded
6. **File → Export → YOLO Pose** (or **Data → Train → Train YOLO → Pose / keypoints**) — the check lists anything to fix first

### Measuring in Millimetres

1. **Measure → Calibrate Scale**, drag along something of known length (a ruler, a scale bar) and type its length in mm
2. The Properties panel, the plot labels and the CSV now show mm as well (the scale is saved with the project)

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
| Keypoints Tool | K |
| Keypoint Schema for Class | Ctrl+K |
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
| Redo | Ctrl+Y or Ctrl+Shift+Z |
| Delete Selected | Delete |
| Delete All | Ctrl+Shift+Delete |
| Plot Labeled Images | Ctrl+Shift+P |
| Brush | E |
| Copy Labels from Previous Image | Ctrl+Shift+V |
| Link Object IDs from Previous Image | Ctrl+Shift+L |
| Accept Proposals & Next | Y |
| Reject Proposals & Next | N |
| Toggle Image Reviewed | M |
| Line Tool | I |
| Point Tool | . |
| Ellipse Tool (Shift = circle) | C |
| Merge Overlapping Shapes | Ctrl+Alt+M |
| Subtract Overlapping Shapes | Ctrl+Alt+S |
| Split Along a Line | Ctrl+Alt+X |
| Crosshair | X |
| Onion Skin | Ctrl+Shift+O |
| Next Unlabelled Image | U |
| Next Image with Proposals | J |
| Next Image Assigned to Me | Ctrl+J |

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

### Keypoints Tool (K)

| Action | How to |
|--------|--------|
| Place the next keypoint (visible) | Click |
| Place it as occluded | Shift+click |
| Skip a keypoint (not labeled) | X |
| Choose which keypoint to place | [ and ], or double-click it in the Keypoints panel |
| Remove the last keypoint placed | Backspace (Ctrl+Z undoes any step) |
| Drop the skeleton template into a box | Drag a box (right-to-left = mirrored) |
| Mirror an instance | Mirror button in the Keypoints panel |
| Finish the instance | Enter or Escape |
| Continue an existing instance | Select it, or Ctrl+click it |
| Move a keypoint | Drag it (instance selected, any tool) |
| Visibility / delete / move a keypoint | Right-click it, or use the Keypoints panel |
| Show every keypoint's name | Keypoints → Show All Keypoint Names |

### Brush (E)

| Action | How to |
|--------|--------|
| Choose the shape to edit | Select it first, or Ctrl+click it |
| Paint (add to the mask) | Left-drag |
| Erase | Right-drag |
| Brush size | [ and ] |
| Paint a new shape | Escape (stop editing), then left-drag |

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

### For Data Generation and Measurements
- pandas
- scikit-image (GLCM texture features, pixel areas)
- matplotlib (dataset statistics charts)

## Training Studio

**Data → Train → Training Studio...** opens a separate window for the full training loop on your annotations:

- **Datasets:** immutable versions, validation, splits and analytics.
- **Training:**
  - Models: YOLO26 detection/segmentation/**pose**, SAM 2.1 fine-tuning, RT-DETR and Mask R-CNN (torchvision, BSD-3 licence: an option when AGPL is a problem).
  - **Pose estimation:** three frameworks on the same keypoint labels, either annotated in the app or uploaded as a YOLO pose, COCO keypoints or **DeepLabCut** dataset:
    - **Ultralytics YOLO** pose (YOLO26 / YOLO11 / YOLOv8), in the app's own environment.
    - **DeepLabCut 3** (PyTorch engine; ResNet-50 / 101, HRNet-W18 / W32 / W48), one animal per image.
    - **MMPose RTMPose** (Tiny / Small / Medium / Large from the COCO weights, or Medium from the AP-10K animal weights). It is top-down: give it a YOLO detector in the playground, or with one animal per image it looks at the whole image and then crops around the keypoints it found.
    - Evaluation reports keypoint AP (OKS, the COCO keypoint metric), and mean pixel error and PCK@0.1 per landmark, for every framework, so their models compare directly. The playground draws predicted keypoints with the class's skeleton (keypoint confidence and the MMPose detector are set there), and predictions come back as keypoint proposals to review.
  - **Separate environments:** DeepLabCut and MMPose pin their own PyTorch / NumPy versions, so each runs in its own conda environment and the app's environment is never changed. **Studio → Settings → Pose frameworks → Set up environment...** creates it as a background job (`annotator-dlc` / `annotator-mmpose`; a large download; CUDA PyTorch on NVIDIA GPUs, including the RTX 50 series). Or point the Studio at the `python.exe` of an environment you already have. **Check** verifies it. Training, evaluation and prediction run there as subprocesses, with live epochs, metrics, stop and resume like any Studio job. The trained model is a bundle (the framework's config + weights) in the registry. DeepLabCut is LGPL-3.0; MMPose and the RTMPose weights are Apache-2.0.
  - Tools: an augmentation editor using Albumentations.
  - Jobs: background jobs that can be stopped and resumed.
- **Experiments:** monitoring and comparison, plus Optuna hyperparameter search. Optionally mirrored to **TensorBoard** (`tensorboard --logdir <workspace>/tensorboard`) and **MLflow** (enter a tracking URI on the Training page; needs `pip install mlflow`).
- **Models and evaluation:** a model registry, evaluation with an error viewer, and an inference playground. **Model card...** writes an HTML or Markdown card per model: classes with their training counts, dataset version, hyperparameters, metrics, evaluations, licence and limitations.
- **Active learning and export:** predictions come back as *unreviewed proposals*, never as ground truth; export to ONNX and other formats.

From the command line:

```bash
python main.py studio                      # open the Studio window on its own
python main.py studio-jobs list            # list background jobs
python main.py studio-jobs run             # run the job queue in this terminal until it is empty
python main.py studio-jobs cancel <job_id> # graceful stop (--force to kill)
python main.py studio-jobs resume <experiment_id>
```

The workspace defaults to `~/ImageAnnotatorStudio`. Change it in Studio → Settings or with `ANNOTATOR_STUDIO_HOME`.

Documentation: [user guide](docs/training_studio/USER_GUIDE.md) · [architecture](docs/training_studio/ARCHITECTURE.md) ·
[adding a model adapter](docs/training_studio/ADDING_ADAPTERS.md) · [measured test results](docs/training_studio/TEST_RESULTS.md) ·
[checklist](docs/training_studio/CHECKLIST.md) · [example configs](docs/training_studio/examples/)

## Tests

```bash
pip install -r requirements.txt   # includes pytest, pytest-qt and pycocotools
python -m pytest                  # no models or GPU needed; runs the window offscreen
```

## Project Structure

```
image-annotator/
├── main.py                 # Entry point (app, or batch mode: plot / check / stats)
├── requirements.txt        # Dependencies (including pytest)
├── tests/                  # Automated tests
├── weights/                # Model checkpoints (not in the repository)
│   └── sam3.pt            # SAM3 checkpoint
└── src/
    ├── app.py              # Application setup and theme
    ├── cli.py              # Batch mode
    ├── main_window.py      # Main window (menus, toolbar, signals, state)
    ├── main_window_features.py # Review, measurement, automation and workflow features
    ├── main_window_keypoints.py # Keypoint annotation, schemas, keypoint exports
    ├── training/           # YOLO training runner (separate process)
    ├── canvas/             # Canvas components
    │   ├── canvas_view.py  # Zoom/pan view with tool event forwarding
    │   ├── canvas_scene.py # Scene management, annotation rendering
    │   └── items/          # Visual items (polygon, bbox, OBB, keypoints, vertex handles)
    ├── tools/              # Annotation tools (select, pan, polygon, smart, bbox, obb, keypoints, brush)
    ├── models/             # Data models (Project, ImageEntry, Annotation types, ClassDefinition)
    ├── widgets/            # UI panels
    │   ├── class_panel.py          # Class list with search, colors, hotkeys
    │   ├── annotation_panel.py     # Annotation tree with visibility/lock
    │   ├── properties_panel.py     # Annotation detail editor
    │   ├── yolo_panel.py           # YOLO prediction controls
    │   ├── sam3_panel.py           # SAM3 text prompt dock panel
    │   ├── sam3_text_dialog.py     # SAM3 standalone dialog
    │   ├── keypoint_widgets.py     # Keypoint schema editor, Keypoints panel, keypoint export check
    │   ├── sam_settings_dialog.py  # SAM2 configuration
    │   └── data_generator_dialog.py # Data generation UI
    ├── io/                 # Import/Export (YOLO, COCO, SAM2) and analysis
    │   ├── project_io.py   # Save/load with atomic writes and crash recovery
    │   ├── exporters.py    # Format-specific importers and exporters
    │   ├── keypoint_io.py  # YOLO Pose, CVAT, Datumaro, keypoint JSON/CSV, export checks
    │   ├── label_plotter.py # Drawing labels on images
    │   ├── measure.py      # Per-object measurements
    │   ├── shape_ops.py    # Shape conversion, copying, IoU
    │   ├── tracking.py     # Object IDs across images
    │   ├── label_checks.py # Label quality checks
    │   ├── agreement.py    # Annotator comparison
    │   └── dataset_stats.py # Dataset statistics
    ├── sam/                # SAM2 and SAM3 integration (services + workers)
    ├── yolo/               # YOLO integration (service + worker)
    ├── workers/            # Background workers (data generation, batch prediction)
    └── commands/           # Undo/redo commands for all annotation operations
```

## License

MIT License — See LICENSE file for details.

## Acknowledgments

- [Segment Anything (SAM/SAM3)](https://github.com/facebookresearch/segment-anything) by Meta AI
- [Ultralytics YOLO & SAM3](https://github.com/ultralytics/ultralytics)
- [PySide6](https://doc.qt.io/qtforpython-6/) by The Qt Company
