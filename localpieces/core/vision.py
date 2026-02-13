"""Computer vision - face detection, QR/barcode, image comparison, features."""
from __future__ import annotations
import logging
import io
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False


class VisionEngine:
    """Computer vision operations beyond OCR."""

    def __init__(self):
        self.available = CV2_AVAILABLE

    def detect_faces(self, image_bytes: bytes) -> list[dict]:
        """Detect faces using Haar cascades."""
        if not self.available:
            return []
        try:
            img_array = self._bytes_to_cv2(image_bytes)
            gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
            cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
            faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
            return [{"x": int(x), "y": int(y), "width": int(w), "height": int(h)}
                    for (x, y, w, h) in faces]
        except Exception as e:
            logger.error(f"Face detection failed: {e}")
            return []

    def detect_qr_barcode(self, image_bytes: bytes) -> list[dict]:
        """Detect QR codes and barcodes."""
        if not self.available:
            return []
        try:
            img_array = self._bytes_to_cv2(image_bytes)
            detector = cv2.QRCodeDetector()
            data, bbox, _ = detector.detectAndDecode(img_array)
            codes = []
            if bbox is not None and data:
                points = bbox[0]
                x_min = int(min(p[0] for p in points))
                y_min = int(min(p[1] for p in points))
                x_max = int(max(p[0] for p in points))
                y_max = int(max(p[1] for p in points))
                codes.append({
                    "type": "QR_CODE",
                    "content": data,
                    "bbox": {"x": x_min, "y": y_min,
                             "width": x_max - x_min, "height": y_max - y_min},
                })
            return codes
        except Exception as e:
            logger.error(f"QR/barcode detection failed: {e}")
            return []

    def compute_features(self, image_bytes: bytes) -> dict:
        """Compute SIFT visual features from an image."""
        if not self.available:
            return {"keypoints": 0, "descriptors": None}
        try:
            img_array = self._bytes_to_cv2(image_bytes)
            gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
            sift = cv2.SIFT_create()
            keypoints, descriptors = sift.detectAndCompute(gray, None)
            return {
                "keypoints": len(keypoints) if keypoints else 0,
                "descriptor_shape": list(descriptors.shape) if descriptors is not None else None,
            }
        except Exception as e:
            logger.error(f"Feature computation failed: {e}")
            return {"keypoints": 0, "descriptors": None}

    def compare_images(self, image1_bytes: bytes, image2_bytes: bytes) -> float:
        """Compare two images and return similarity score [0-1]."""
        if not self.available:
            return 0.0
        try:
            img1 = self._bytes_to_cv2(image1_bytes)
            img2 = self._bytes_to_cv2(image2_bytes)
            # Resize to same dimensions
            h = min(img1.shape[0], img2.shape[0])
            w = min(img1.shape[1], img2.shape[1])
            img1 = cv2.resize(img1, (w, h))
            img2 = cv2.resize(img2, (w, h))
            mse = float(np.mean((img1.astype(float) - img2.astype(float)) ** 2))
            similarity = 1.0 / (1.0 + mse)
            return min(similarity, 1.0)
        except Exception as e:
            logger.error(f"Image comparison failed: {e}")
            return 0.0

    def get_image_info(self, image_bytes: bytes) -> dict:
        """Get basic image information."""
        try:
            img = Image.open(io.BytesIO(image_bytes))
            return {
                "width": img.width,
                "height": img.height,
                "format": img.format or "unknown",
                "mode": img.mode,
                "size_bytes": len(image_bytes),
            }
        except Exception as e:
            return {"error": str(e)}

    def detect_aruco(self, image_bytes: bytes) -> list[dict]:
        """Detect ArUco markers in an image."""
        if not self.available:
            return []
        try:
            img_array = self._bytes_to_cv2(image_bytes)
            gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)

            # Try multiple ArUco dictionaries
            aruco_dicts = [
                ("DICT_4X4_50", cv2.aruco.DICT_4X4_50),
                ("DICT_5X5_50", cv2.aruco.DICT_5X5_50),
                ("DICT_6X6_50", cv2.aruco.DICT_6X6_50),
                ("DICT_ARUCO_ORIGINAL", cv2.aruco.DICT_ARUCO_ORIGINAL),
            ]

            markers = []
            for dict_name, dict_id in aruco_dicts:
                aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
                params = cv2.aruco.DetectorParameters()
                detector = cv2.aruco.ArucoDetector(aruco_dict, params)
                corners, ids, _ = detector.detectMarkers(gray)
                if ids is not None:
                    for i, marker_id in enumerate(ids.flatten()):
                        c = corners[i][0]
                        markers.append({
                            "id": int(marker_id),
                            "dictionary": dict_name,
                            "corners": [[int(p[0]), int(p[1])] for p in c],
                            "center": [int(c[:, 0].mean()), int(c[:, 1].mean())],
                        })
            return markers
        except Exception as e:
            logger.error(f"ArUco detection failed: {e}")
            return []

    def convert_to_webp(self, image_bytes: bytes, quality: int = 80) -> bytes | None:
        """Convert image to WebP format."""
        try:
            img = Image.open(io.BytesIO(image_bytes))
            output = io.BytesIO()
            img.save(output, format="WebP", quality=quality)
            return output.getvalue()
        except Exception as e:
            logger.error(f"WebP conversion failed: {e}")
            return None

    def convert_from_webp(self, webp_bytes: bytes, target_format: str = "PNG") -> bytes | None:
        """Convert WebP to another format."""
        try:
            img = Image.open(io.BytesIO(webp_bytes))
            output = io.BytesIO()
            img.save(output, format=target_format)
            return output.getvalue()
        except Exception as e:
            logger.error(f"WebP to {target_format} conversion failed: {e}")
            return None

    # ─── Advanced CV (from libimp.dylib RE) ─────────────────

    def canny_edges(self, image_bytes: bytes, low: int = 50, high: int = 150) -> dict:
        """Canny edge detection."""
        if not self.available:
            return {"error": "OpenCV not available"}
        try:
            img = self._bytes_to_cv2(image_bytes)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            edges = cv2.Canny(blurred, low, high)
            edge_pixels = int(np.count_nonzero(edges))
            total_pixels = edges.shape[0] * edges.shape[1]
            return {
                "edge_pixels": edge_pixels,
                "total_pixels": total_pixels,
                "edge_density": round(edge_pixels / total_pixels, 4),
                "shape": list(edges.shape),
            }
        except Exception as e:
            return {"error": str(e)}

    def optical_flow_farneback(self, img1_bytes: bytes, img2_bytes: bytes) -> dict:
        """Dense optical flow between two frames (Farneback method)."""
        if not self.available:
            return {"error": "OpenCV not available"}
        try:
            im1 = cv2.cvtColor(self._bytes_to_cv2(img1_bytes), cv2.COLOR_BGR2GRAY)
            im2 = cv2.cvtColor(self._bytes_to_cv2(img2_bytes), cv2.COLOR_BGR2GRAY)
            h, w = min(im1.shape[0], im2.shape[0]), min(im1.shape[1], im2.shape[1])
            im1 = cv2.resize(im1, (w, h))
            im2 = cv2.resize(im2, (w, h))
            flow = cv2.calcOpticalFlowFarneback(im1, im2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            return {
                "mean_magnitude": float(np.mean(mag)),
                "max_magnitude": float(np.max(mag)),
                "mean_angle_deg": float(np.mean(np.degrees(ang))),
                "motion_detected": bool(np.mean(mag) > 1.0),
                "shape": [h, w],
            }
        except Exception as e:
            return {"error": str(e)}

    def template_match(self, image_bytes: bytes, template_bytes: bytes,
                       method: str = "ccoeff_normed") -> dict:
        """Template matching - find a template in an image."""
        if not self.available:
            return {"error": "OpenCV not available"}
        try:
            methods = {
                "sqdiff": cv2.TM_SQDIFF_NORMED,
                "ccorr": cv2.TM_CCORR_NORMED,
                "ccoeff_normed": cv2.TM_CCOEFF_NORMED,
            }
            cv_method = methods.get(method, cv2.TM_CCOEFF_NORMED)
            img = self._bytes_to_cv2(image_bytes)
            tmpl = self._bytes_to_cv2(template_bytes)
            gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            gray_tmpl = cv2.cvtColor(tmpl, cv2.COLOR_BGR2GRAY)
            result = cv2.matchTemplate(gray_img, gray_tmpl, cv_method)
            min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)
            # For SQDIFF, minimum is best match
            if method == "sqdiff":
                best_loc = min_loc
                confidence = 1.0 - min_val
            else:
                best_loc = max_loc
                confidence = max_val
            h, w = gray_tmpl.shape
            return {
                "match_location": {"x": int(best_loc[0]), "y": int(best_loc[1])},
                "match_size": {"width": w, "height": h},
                "confidence": round(float(confidence), 4),
                "method": method,
            }
        except Exception as e:
            return {"error": str(e)}

    def perspective_transform(self, image_bytes: bytes,
                              src_points: list[list[int]],
                              dst_points: list[list[int]],
                              output_size: list[int] | None = None) -> bytes | None:
        """Apply perspective transformation (4-point homography)."""
        if not self.available:
            return None
        try:
            img = self._bytes_to_cv2(image_bytes)
            src = np.float32(src_points)
            dst = np.float32(dst_points)
            M = cv2.getPerspectiveTransform(src, dst)
            size = tuple(output_size) if output_size else (img.shape[1], img.shape[0])
            warped = cv2.warpPerspective(img, M, size)
            _, buf = cv2.imencode(".png", warped)
            return buf.tobytes()
        except Exception as e:
            logger.error(f"Perspective transform failed: {e}")
            return None

    def morphological_ops(self, image_bytes: bytes, operation: str = "dilate",
                          kernel_size: int = 5, iterations: int = 1) -> dict:
        """Apply morphological operations (from Leptonica RE)."""
        if not self.available:
            return {"error": "OpenCV not available"}
        try:
            img = self._bytes_to_cv2(image_bytes)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
            ops = {
                "erode": lambda: cv2.erode(gray, kernel, iterations=iterations),
                "dilate": lambda: cv2.dilate(gray, kernel, iterations=iterations),
                "open": lambda: cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel, iterations=iterations),
                "close": lambda: cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel, iterations=iterations),
                "gradient": lambda: cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, kernel),
                "tophat": lambda: cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel),
                "blackhat": lambda: cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel),
            }
            fn = ops.get(operation)
            if not fn:
                return {"error": f"Unknown op: {operation}. Available: {list(ops.keys())}"}
            result = fn()
            return {
                "operation": operation,
                "kernel_size": kernel_size,
                "iterations": iterations,
                "nonzero_before": int(np.count_nonzero(gray)),
                "nonzero_after": int(np.count_nonzero(result)),
                "shape": list(result.shape),
            }
        except Exception as e:
            return {"error": str(e)}

    def connected_components(self, image_bytes: bytes, threshold: int = 127) -> dict:
        """Connected component analysis (BLOBNBOX from RE)."""
        if not self.available:
            return {"error": "OpenCV not available"}
        try:
            img = self._bytes_to_cv2(image_bytes)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary)
            components = []
            for i in range(1, num_labels):  # skip background (0)
                x, y, w, h, area = stats[i]
                cx, cy = centroids[i]
                components.append({
                    "id": i,
                    "x": int(x), "y": int(y), "width": int(w), "height": int(h),
                    "area": int(area),
                    "centroid": [round(float(cx), 1), round(float(cy), 1)],
                })
            # Sort by area descending
            components.sort(key=lambda c: c["area"], reverse=True)
            return {
                "num_components": num_labels - 1,
                "components": components[:50],
            }
        except Exception as e:
            return {"error": str(e)}

    def bilateral_filter(self, image_bytes: bytes, d: int = 9,
                         sigma_color: float = 75, sigma_space: float = 75) -> bytes | None:
        """Bilateral filter - edge-preserving smoothing."""
        if not self.available:
            return None
        try:
            img = self._bytes_to_cv2(image_bytes)
            filtered = cv2.bilateralFilter(img, d, sigma_color, sigma_space)
            _, buf = cv2.imencode(".png", filtered)
            return buf.tobytes()
        except Exception as e:
            logger.error(f"Bilateral filter failed: {e}")
            return None

    def color_space_convert(self, image_bytes: bytes, target: str = "hsv") -> dict:
        """Convert image to different color spaces and return stats."""
        if not self.available:
            return {"error": "OpenCV not available"}
        try:
            img = self._bytes_to_cv2(image_bytes)
            conversions = {
                "hsv": cv2.COLOR_BGR2HSV,
                "lab": cv2.COLOR_BGR2LAB,
                "gray": cv2.COLOR_BGR2GRAY,
                "yuv": cv2.COLOR_BGR2YUV,
            }
            code = conversions.get(target)
            if not code:
                return {"error": f"Unknown target: {target}. Available: {list(conversions.keys())}"}
            converted = cv2.cvtColor(img, code)
            if len(converted.shape) == 2:
                channels = {"gray": {"mean": float(converted.mean()), "std": float(converted.std())}}
            else:
                channel_names = {"hsv": ["H", "S", "V"], "lab": ["L", "a", "b"], "yuv": ["Y", "U", "V"]}
                names = channel_names.get(target, ["C0", "C1", "C2"])
                channels = {}
                for i, name in enumerate(names):
                    ch = converted[:, :, i]
                    channels[name] = {"mean": round(float(ch.mean()), 2), "std": round(float(ch.std()), 2),
                                      "min": int(ch.min()), "max": int(ch.max())}
            return {"target": target, "channels": channels, "shape": list(converted.shape)}
        except Exception as e:
            return {"error": str(e)}

    def _bytes_to_cv2(self, image_bytes: bytes):
        """Convert bytes to OpenCV image array."""
        img_array = np.frombuffer(image_bytes, dtype=np.uint8)
        return cv2.imdecode(img_array, cv2.IMREAD_COLOR)
