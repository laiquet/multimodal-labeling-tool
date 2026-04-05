"""
Data generator worker for spot analysis.

Runs the grayscale and GLCM analysis script in a background thread.
"""
import os
import time
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from PySide6.QtCore import QThread, Signal

try:
    from skimage.feature import graycomatrix, graycoprops
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False


class DataGeneratorWorker(QThread):
    """
    Worker thread for generating spot analysis data.
    
    Signals:
        progress: (current, total, message) - Progress updates
        finished_success: (spotwise_path, global_path) - Completed successfully
        finished_error: (error_message) - Completed with error
    """
    
    progress = Signal(int, int, str)
    finished_success = Signal(str, str)
    finished_error = Signal(str)
    
    def __init__(self, images_dir: str, labels_dir: str, output_dir: str, parent=None):
        super().__init__(parent)
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.output_dir = output_dir
        self._cancelled = False
    
    def cancel(self):
        """Request cancellation of the worker."""
        self._cancelled = True
    
    def run(self):
        """Run the data generation process."""
        try:
            if not HAS_SKIMAGE:
                self.finished_error.emit("scikit-image is required. Install with: pip install scikit-image")
                return
            
            # Load paths
            self.progress.emit(0, 100, "Loading file paths...")
            img_paths = self._load_paths(self.images_dir)
            lbl_paths = self._load_paths(self.labels_dir)
            
            if not img_paths:
                self.finished_error.emit(f"No images found in {self.images_dir}")
                return
            
            if not lbl_paths:
                self.finished_error.emit(f"No labels found in {self.labels_dir}")
                return
            
            # Load bbox detections
            self.progress.emit(5, 100, "Loading label detections...")
            lbls_det = self._load_bbox_dets(lbl_paths)
            
            # Sort paths
            sorted_fish_paths = dict(sorted(img_paths.items(), key=lambda x: self._sorting_custom(x[0])))
            
            # Filter to only images that have labels
            valid_samples = [k for k in sorted_fish_paths.keys() if k in lbls_det and lbls_det[k]]
            if not valid_samples:
                self.finished_error.emit("No matching image-label pairs found")
                return
            
            # Run grayscale analysis
            self.progress.emit(10, 100, "Running grayscale analysis...")
            global_signature = self._grayscale_spotswise(sorted_fish_paths, lbls_det, valid_samples)
            
            if self._cancelled:
                self.finished_error.emit("Cancelled by user")
                return
            
            # Run GLCM analysis
            self.progress.emit(55, 100, "Running GLCM analysis...")
            global_signature_glcm = self._grayscale_signature_spotswise_glcm(sorted_fish_paths, lbls_det, valid_samples)
            
            if self._cancelled:
                self.finished_error.emit("Cancelled by user")
                return
            
            # Create DataFrames
            self.progress.emit(90, 100, "Creating output files...")
            
            sorted_data = dict(sorted(global_signature.items(), key=lambda x: self._sorting_custom(x[0])))
            cols = ['Name', 'spot', 'spot_grayscale', 'background_grayscale', 'difference', 'normalized', 'contrast', 'Area']
            spotwise_data_fish = pd.DataFrame.from_dict(sorted_data, orient='index', columns=cols)
            
            sorted_data_glcm = dict(sorted(global_signature_glcm.items(), key=lambda x: self._sorting_custom(x[0])))
            cols_glcm = ['Name', 'spot', 'contrast_GLCM', 'correlation', 'energy', 'dissimilarity', 'homogeneity']
            spotwise_data_fish_glcm = pd.DataFrame.from_dict(sorted_data_glcm, orient='index', columns=cols_glcm)
            
            # Combine DataFrames
            complete_df = pd.DataFrame()
            complete_df[spotwise_data_fish.columns] = spotwise_data_fish
            complete_df[spotwise_data_fish_glcm.columns[2:]] = spotwise_data_fish_glcm[spotwise_data_fish_glcm.columns[2:]]
            
            # Create global data
            global_data = self._create_global_data(complete_df)
            
            # Save files
            os.makedirs(self.output_dir, exist_ok=True)
            spotwise_path = os.path.join(self.output_dir, 'spotwise_data.csv')
            global_path = os.path.join(self.output_dir, 'global_data.csv')
            
            complete_df.to_csv(spotwise_path, index=False)
            global_data.to_csv(global_path, index=False)
            
            self.progress.emit(100, 100, "Complete!")
            self.finished_success.emit(spotwise_path, global_path)
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.finished_error.emit(str(e))
    
    def _load_paths(self, directory: str) -> dict:
        """Load file paths from directory."""
        paths = {}
        if os.path.exists(directory):
            for f in sorted(os.listdir(directory)):
                name = f.rsplit('.', 1)[0]
                paths[name] = os.path.join(directory, f)
        return paths
    
    def _load_bbox_dets(self, lbl_paths: dict) -> dict:
        """Load bounding box detections from label files."""
        lbls_det = {}
        for key, path in lbl_paths.items():
            try:
                with open(path, 'r') as file:
                    content = file.readlines()
                    mini_list = []
                    for line in content:
                        parts = line.split()[1:]  # Skip class
                        if parts:
                            mini_list.append(parts)
                    lbls_det[key] = mini_list
            except Exception as e:
                print(f"Error loading {path}: {e}")
                lbls_det[key] = []
        return lbls_det
    
    def _sorting_custom(self, det_dict: str):
        """Custom sorting function for fish data."""
        try:
            parts = det_dict.split('_')
            fish_id = int(parts[1])
            side = parts[-2] if len(parts) > 2 else ''
            return fish_id, side
        except:
            return 0, ''
    
    def _polygon_area_centroid(self, coords):
        """Calculate polygon area centroid."""
        pts = np.asarray(coords, dtype=float)
        if pts.ndim == 1:
            pts = pts.reshape(-1, 2)
        
        x = pts[:, 0]
        y = pts[:, 1]
        
        x2 = np.roll(x, -1)
        y2 = np.roll(y, -1)
        
        cross = x * y2 - x2 * y
        A = cross.sum() / 2.0
        
        if A == 0:
            return pts.mean(axis=0)
        
        Cx = ((x + x2) * cross).sum() / (6.0 * A)
        Cy = ((y + y2) * cross).sum() / (6.0 * A)
        return Cx, Cy
    
    def _scale_polygon(self, coords, scale=2.0, center=None):
        """Scale polygon about its centroid."""
        pts = np.asarray(coords, dtype=float)
        if pts.ndim == 1:
            pts = pts.reshape(-1, 2)
        
        if center is None:
            cx, cy = self._polygon_area_centroid(pts)
        else:
            cx, cy = center
        
        center_vec = np.array([cx, cy], dtype=float)
        scaled = (pts - center_vec) * scale + center_vec
        return scaled
    
    def _grayscale_spotswise(self, img_paths: dict, lbls_det: dict, samples: list) -> dict:
        """Process grayscale signatures for each spot."""
        global_signature = {}
        total = len(samples)
        
        for idx, ip in enumerate(samples):
            if self._cancelled:
                break
            
            progress = 10 + int((idx / total) * 45)
            self.progress.emit(progress, 100, f"Grayscale: {ip}")
            
            if ip not in img_paths or ip not in lbls_det:
                continue
            
            try:
                image_RGB = Image.open(img_paths[ip]).convert('RGB')
                image_pil = image_RGB.convert('L')
                image_pil = image_pil.resize((1080, 1080), Image.Resampling.BICUBIC)
                image = np.array(image_pil, dtype=np.uint8)
                
                for i in range(len(lbls_det[ip])):
                    vertices = np.array([float(x) for x in lbls_det[ip][i]])
                    
                    pixel_vertices_flat = [
                        vertices[j] * image.shape[1] if j % 2 == 0 else vertices[j] * image.shape[0]
                        for j in range(len(vertices))
                    ]
                    
                    pixel_vertices = np.array(pixel_vertices_flat, dtype=float).reshape(-1, 2)
                    doubled = self._scale_polygon(pixel_vertices, 1.5)
                    
                    pixel_vertices_xy = [tuple(map(int, p)) for p in pixel_vertices]
                    doubled_xy = [tuple(map(int, p)) for p in doubled]
                    
                    h, w = image.shape[:2]
                    mask_original = Image.new('L', (w, h), 0)
                    mask_doubled = Image.new('L', (w, h), 0)
                    
                    draw_original = ImageDraw.Draw(mask_original)
                    draw_doubled = ImageDraw.Draw(mask_doubled)
                    
                    draw_original.polygon(pixel_vertices_xy, outline=1, fill=1)
                    draw_doubled.polygon(doubled_xy, outline=1, fill=1)
                    
                    mask_np_original = np.array(mask_original, dtype=np.uint8)
                    mask_np_doubled = np.array(mask_doubled, dtype=np.uint8)
                    
                    seg_spot_original = np.bitwise_and(image, mask_np_original * 255)
                    
                    ring_mask = (mask_np_doubled.astype(bool) & ~mask_np_original.astype(bool)).astype(np.uint8)
                    seg_spot_doubled = np.bitwise_and(image, ring_mask * 255)
                    
                    seg_spot_original = seg_spot_original / 255.0
                    seg_spot_doubled = seg_spot_doubled / 255.0
                    
                    orig_pixels = seg_spot_original[seg_spot_original != 0.0]
                    doubled_pixels = seg_spot_doubled[seg_spot_doubled != 0.0]
                    
                    ss_original = orig_pixels.mean() if len(orig_pixels) > 0 else 0
                    ss_doubled = doubled_pixels.mean() if len(doubled_pixels) > 0 else 1
                    
                    change = ss_original - ss_doubled
                    normalized = ss_original / ss_doubled if ss_doubled != 0 else 0
                    contrast = change / ss_doubled if ss_doubled != 0 else 0
                    
                    global_signature[f'{ip}_Spot_{i}'] = np.array([
                        ip, i, ss_original, ss_doubled, change, normalized, contrast, len(orig_pixels)
                    ])
            except Exception as e:
                print(f"Error processing {ip}: {e}")
        
        return global_signature
    
    def _polygon_to_bounding_box(self, polygon):
        """Convert polygon to bounding box."""
        xs = [p[0] for p in polygon]
        ys = [p[1] for p in polygon]
        min_x, max_x = int(min(xs)), int(max(xs))
        min_y, max_y = int(min(ys)), int(max(ys))
        return (min_x, min_y, max_x, max_y)
    
    def _grayscale_signature_spotswise_glcm(self, img_paths: dict, lbls_det: dict, samples: list) -> dict:
        """Process GLCM texture features for each spot."""
        global_signature = {}
        total = len(samples)
        
        for idx, ip in enumerate(samples):
            if self._cancelled:
                break
            
            progress = 55 + int((idx / total) * 35)
            self.progress.emit(progress, 100, f"GLCM: {ip}")
            
            if ip not in img_paths or ip not in lbls_det:
                continue
            
            try:
                image_pil = Image.open(img_paths[ip]).convert('L')
                image = np.array(image_pil, dtype=np.uint8)
                
                for i in range(len(lbls_det[ip])):
                    vertices = np.array([float(x) for x in lbls_det[ip][i]])
                    pixel_vertices = [
                        int(vertices[j] * image.shape[1] if j % 2 == 0 else vertices[j] * image.shape[0])
                        for j in range(len(vertices))
                    ]
                    
                    mask = Image.new('L', (image.shape[1], image.shape[0]), 0)
                    ImageDraw.Draw(mask).polygon(pixel_vertices, outline=1, fill=1)
                    mask_np = np.array(mask, dtype=np.uint8)
                    
                    seg_spot = np.bitwise_and(image, mask_np * 255)
                    spot_image = seg_spot.astype(np.uint8)
                    img_spot = Image.fromarray(spot_image, mode='L')
                    
                    bbox = self._polygon_to_bounding_box(np.array(pixel_vertices).reshape(-1, 2))
                    cropped_image = img_spot.crop(bbox)
                    cropped_image_arr = np.array(cropped_image)
                    
                    # Skip if cropped image is too small
                    if cropped_image_arr.shape[0] < 2 or cropped_image_arr.shape[1] < 2:
                        continue
                    
                    glcm = graycomatrix(
                        cropped_image_arr, 
                        distances=[1], 
                        angles=[0, np.pi/4, np.pi/2, 3*np.pi/4, np.pi, 5*np.pi/4, 3*np.pi/2, 7*np.pi/4],
                        levels=256,
                        symmetric=True, 
                        normed=True
                    )
                    
                    contrast = graycoprops(glcm, 'contrast')[0, 0]
                    dissimilarity = graycoprops(glcm, 'dissimilarity')[0, 0]
                    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
                    energy = graycoprops(glcm, 'energy')[0, 0]
                    correlation = graycoprops(glcm, 'correlation')[0, 0]
                    
                    global_signature[f'{ip}_Spot_{i}'] = np.array([
                        ip, i, contrast, correlation, energy, dissimilarity, homogeneity
                    ])
            except Exception as e:
                print(f"Error processing GLCM for {ip}: {e}")
        
        return global_signature
    
    def _create_global_data(self, complete_df: pd.DataFrame) -> pd.DataFrame:
        """Create aggregated global data per fish."""
        fish_ids = np.unique(complete_df['Name'].values)
        
        data = {
            'Name': [],
            'Spots': [],
            'spots_grayscale': [],
            'Area': [],
            'background_grayscale': [],
            'difference': [],
            'normalized': [],
            'contrast': [],
            'contrast_glcm': [],
            'Coorelation': [],
            'Energy': [],
            'Dissimilarity': [],
            'Homogeneity': []
        }
        
        for fid in fish_ids:
            fish_data = complete_df[complete_df['Name'] == fid]
            
            data['Name'].append(fid)
            data['Spots'].append(fish_data['spot'].count())
            data['spots_grayscale'].append(fish_data['spot_grayscale'].astype(float).mean())
            data['Area'].append(fish_data['Area'].astype(int).sum())
            data['background_grayscale'].append(fish_data['background_grayscale'].astype(float).mean())
            data['difference'].append(fish_data['difference'].astype(float).mean())
            data['normalized'].append(fish_data['normalized'].astype(float).mean())
            data['contrast'].append(fish_data['contrast'].astype(float).mean())
            
            # GLCM columns may not exist if no GLCM data was collected
            if 'contrast_GLCM' in fish_data.columns:
                data['contrast_glcm'].append(fish_data['contrast_GLCM'].astype(float).mean())
                data['Coorelation'].append(fish_data['correlation'].astype(float).mean())
                data['Energy'].append(fish_data['energy'].astype(float).mean())
                data['Dissimilarity'].append(fish_data['dissimilarity'].astype(float).mean())
                data['Homogeneity'].append(fish_data['homogeneity'].astype(float).mean())
            else:
                data['contrast_glcm'].append(0)
                data['Coorelation'].append(0)
                data['Energy'].append(0)
                data['Dissimilarity'].append(0)
                data['Homogeneity'].append(0)
        
        return pd.DataFrame(data)
