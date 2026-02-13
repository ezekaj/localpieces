"""OCR engine with OpenCV preprocessing, confidence scoring, and job queue."""
from __future__ import annotations
import logging
import io
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from PIL import Image

logger = logging.getLogger(__name__)

try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False

try:
    import cv2
    import numpy as np
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False


class OCREngine:
    """Extract text from images with preprocessing and confidence scores."""

    def __init__(self):
        self.available = TESSERACT_AVAILABLE
        if self.available:
            try:
                pytesseract.get_tesseract_version()
            except Exception:
                self.available = False

    def preprocess_image(self, img_array) -> any:
        """Apply grayscale -> Gaussian blur -> Otsu threshold for better OCR."""
        if not CV2_AVAILABLE:
            return img_array
        try:
            # Convert to grayscale
            if len(img_array.shape) == 3:
                gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
            else:
                gray = img_array
            # Gaussian blur to reduce noise
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            # Otsu threshold for binary image
            _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            return thresh
        except Exception as e:
            logger.warning(f"Preprocessing failed, using raw image: {e}")
            return img_array

    def enhance_image(self, img_array) -> any:
        """Apply CLAHE enhancement for better contrast."""
        if not CV2_AVAILABLE:
            return img_array
        try:
            if len(img_array.shape) == 3:
                lab = cv2.cvtColor(img_array, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
                l = clahe.apply(l)
                enhanced = cv2.merge([l, a, b])
                return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
            return img_array
        except Exception:
            return img_array

    def extract_text(self, image_path: str | Path) -> str:
        """Extract text from an image file with preprocessing."""
        if not self.available:
            return "[OCR unavailable - tesseract not installed]"
        try:
            img = Image.open(str(image_path))
            if CV2_AVAILABLE:
                img_array = np.array(img)
                processed = self.preprocess_image(img_array)
                img = Image.fromarray(processed)
            return pytesseract.image_to_string(img).strip()
        except Exception as e:
            logger.error(f"OCR failed for {image_path}: {e}")
            return f"[OCR error: {e}]"

    def extract_text_from_bytes(self, image_bytes: bytes) -> str:
        """Extract text from image bytes with preprocessing."""
        if not self.available:
            return "[OCR unavailable - tesseract not installed]"
        try:
            img = Image.open(io.BytesIO(image_bytes))
            if CV2_AVAILABLE:
                img_array = np.array(img)
                processed = self.preprocess_image(img_array)
                img = Image.fromarray(processed)
            return pytesseract.image_to_string(img).strip()
        except Exception as e:
            logger.error(f"OCR failed on image bytes: {e}")
            return f"[OCR error: {e}]"

    def extract_with_confidence(self, image_bytes: bytes, lang: str = "eng") -> list[dict]:
        """Extract text with per-word confidence scores and bounding boxes."""
        if not self.available:
            return []
        try:
            img = Image.open(io.BytesIO(image_bytes))
            if CV2_AVAILABLE:
                img_array = np.array(img)
                processed = self.preprocess_image(img_array)
                img = Image.fromarray(processed)

            data = pytesseract.image_to_data(img, lang=lang, output_type=pytesseract.Output.DICT)
            results = []
            for i in range(len(data['level'])):
                conf = int(data['conf'][i])
                text = data['text'][i].strip()
                if conf > 0 and text:
                    results.append({
                        "text": text,
                        "confidence": conf,
                        "left": data['left'][i],
                        "top": data['top'][i],
                        "width": data['width'][i],
                        "height": data['height'][i],
                        "block": data['block_num'][i],
                        "line": data['line_num'][i],
                    })
            return results
        except Exception as e:
            logger.error(f"OCR confidence extraction failed: {e}")
            return []

    def detect_text_regions(self, image_bytes: bytes) -> list[dict]:
        """Detect bounding boxes of text regions in an image."""
        if not self.available:
            return []
        try:
            img = Image.open(io.BytesIO(image_bytes))
            data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
            regions = []
            for i in range(len(data['level'])):
                if int(data['conf'][i]) > 30:
                    regions.append({
                        "x": data['left'][i],
                        "y": data['top'][i],
                        "width": data['width'][i],
                        "height": data['height'][i],
                    })
            return regions
        except Exception as e:
            logger.error(f"Text region detection failed: {e}")
            return []

    def layout_analysis(self, image_bytes: bytes, lang: str = "eng") -> dict:
        """Analyze page layout: detect text blocks, columns, paragraphs.

        Uses Tesseract page segmentation + connected components for
        structure-aware text extraction (mirrors Leptonica's page layout from RE).
        """
        if not self.available:
            return {"error": "OCR unavailable"}
        try:
            img = Image.open(io.BytesIO(image_bytes))
            if CV2_AVAILABLE:
                img_array = np.array(img)
                processed = self.preprocess_image(img_array)
                img = Image.fromarray(processed)

            # Get detailed page data with block/paragraph/line hierarchy
            data = pytesseract.image_to_data(img, lang=lang, output_type=pytesseract.Output.DICT)

            blocks = {}
            for i in range(len(data["level"])):
                text = data["text"][i].strip()
                conf = int(data["conf"][i])
                if conf < 0 or not text:
                    continue

                block_id = data["block_num"][i]
                par_id = data["par_num"][i]
                line_id = data["line_num"][i]

                if block_id not in blocks:
                    blocks[block_id] = {
                        "block_id": block_id,
                        "paragraphs": {},
                        "x": data["left"][i],
                        "y": data["top"][i],
                        "width": data["width"][i],
                        "height": data["height"][i],
                    }
                block = blocks[block_id]
                # Expand bounding box
                block["x"] = min(block["x"], data["left"][i])
                block["y"] = min(block["y"], data["top"][i])
                bx2 = max(block["x"] + block["width"], data["left"][i] + data["width"][i])
                by2 = max(block["y"] + block["height"], data["top"][i] + data["height"][i])
                block["width"] = bx2 - block["x"]
                block["height"] = by2 - block["y"]

                if par_id not in block["paragraphs"]:
                    block["paragraphs"][par_id] = {"lines": {}}
                par = block["paragraphs"][par_id]

                if line_id not in par["lines"]:
                    par["lines"][line_id] = []
                par["lines"][line_id].append({"text": text, "confidence": conf})

            # Build structured output
            result_blocks = []
            for bid in sorted(blocks.keys()):
                b = blocks[bid]
                paragraphs = []
                full_text_parts = []
                for pid in sorted(b["paragraphs"].keys()):
                    p = b["paragraphs"][pid]
                    lines = []
                    for lid in sorted(p["lines"].keys()):
                        line_text = " ".join(w["text"] for w in p["lines"][lid])
                        line_conf = sum(w["confidence"] for w in p["lines"][lid]) / len(p["lines"][lid])
                        lines.append({"text": line_text, "confidence": round(line_conf, 1)})
                        full_text_parts.append(line_text)
                    paragraphs.append({"lines": lines})

                result_blocks.append({
                    "block_id": bid,
                    "x": b["x"], "y": b["y"],
                    "width": b["width"], "height": b["height"],
                    "paragraphs": paragraphs,
                    "text": "\n".join(full_text_parts),
                })

            return {
                "block_count": len(result_blocks),
                "blocks": result_blocks,
                "full_text": "\n\n".join(b["text"] for b in result_blocks),
            }
        except Exception as e:
            logger.error(f"Layout analysis failed: {e}")
            return {"error": str(e)}

    def enhanced_extract(self, image_bytes: bytes, lang: str = "eng") -> dict:
        """Enhanced OCR with multiple preprocessing pipelines and best result.

        Tries: raw, grayscale+Otsu, CLAHE, morphological denoise, then picks
        the extraction with highest average confidence.
        """
        if not self.available:
            return {"error": "OCR unavailable"}
        try:
            img = Image.open(io.BytesIO(image_bytes))
            img_array = np.array(img) if CV2_AVAILABLE else None

            pipelines = {}

            # Pipeline 1: raw
            pipelines["raw"] = self._ocr_with_score(img, lang)

            if CV2_AVAILABLE and img_array is not None:
                # Pipeline 2: standard preprocessing (grayscale + Otsu)
                processed = self.preprocess_image(img_array)
                pipelines["otsu"] = self._ocr_with_score(Image.fromarray(processed), lang)

                # Pipeline 3: CLAHE enhancement
                enhanced = self.enhance_image(img_array)
                gray_enh = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY) if len(enhanced.shape) == 3 else enhanced
                pipelines["clahe"] = self._ocr_with_score(Image.fromarray(gray_enh), lang)

                # Pipeline 4: morphological denoise (open + close)
                gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY) if len(img_array.shape) == 3 else img_array
                kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
                morph = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
                morph = cv2.morphologyEx(morph, cv2.MORPH_OPEN, kernel)
                _, morph = cv2.threshold(morph, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                pipelines["morphological"] = self._ocr_with_score(Image.fromarray(morph), lang)

            # Pick best pipeline by average confidence
            best_name = max(pipelines, key=lambda k: pipelines[k]["avg_confidence"])
            best = pipelines[best_name]

            return {
                "text": best["text"],
                "best_pipeline": best_name,
                "avg_confidence": best["avg_confidence"],
                "word_count": best["word_count"],
                "pipeline_scores": {k: v["avg_confidence"] for k, v in pipelines.items()},
            }
        except Exception as e:
            logger.error(f"Enhanced OCR failed: {e}")
            return {"error": str(e)}

    def _ocr_with_score(self, pil_img, lang: str = "eng") -> dict:
        """Run OCR and return text + average confidence."""
        try:
            data = pytesseract.image_to_data(pil_img, lang=lang, output_type=pytesseract.Output.DICT)
            words = []
            for i in range(len(data["level"])):
                conf = int(data["conf"][i])
                text = data["text"][i].strip()
                if conf > 0 and text:
                    words.append({"text": text, "confidence": conf})
            text = " ".join(w["text"] for w in words)
            avg = sum(w["confidence"] for w in words) / max(len(words), 1)
            return {"text": text, "avg_confidence": round(avg, 1), "word_count": len(words)}
        except Exception:
            return {"text": "", "avg_confidence": 0, "word_count": 0}

    def extract_from_region(self, image_bytes: bytes, x: int, y: int,
                            width: int, height: int, lang: str = "eng") -> str:
        """Extract text from a specific region of an image."""
        if not self.available:
            return "[OCR unavailable]"
        try:
            img = Image.open(io.BytesIO(image_bytes))
            cropped = img.crop((x, y, x + width, y + height))
            return pytesseract.image_to_string(cropped, lang=lang).strip()
        except Exception as e:
            return f"[OCR error: {e}]"


class OCRJobQueue:
    """Async OCR job queue with background processing and result stitching."""

    def __init__(self, engine: OCREngine | None = None, max_workers: int = 2):
        self.engine = engine or OCREngine()
        self._jobs: dict[str, dict] = {}
        self._queue: deque = deque()
        self._lock = threading.Lock()
        self._workers: list[threading.Thread] = []
        self._running = False
        self._max_workers = max_workers

    def start(self):
        """Start the job queue workers."""
        if self._running:
            return
        self._running = True
        for i in range(self._max_workers):
            t = threading.Thread(target=self._worker_loop, daemon=True, name=f"ocr-worker-{i}")
            t.start()
            self._workers.append(t)
        logger.info(f"OCR job queue started with {self._max_workers} workers")

    def stop(self):
        """Stop the job queue."""
        self._running = False
        self._workers.clear()

    def submit_job(self, image_bytes: bytes, job_type: str = "text",
                   lang: str = "eng", regions: list[dict] | None = None) -> str:
        """Submit an OCR job and return job_id."""
        job_id = str(uuid.uuid4())[:8]
        job = {
            "id": job_id,
            "type": job_type,  # "text", "confidence", "regions", "multi_region"
            "image_bytes": image_bytes,
            "lang": lang,
            "regions": regions or [],
            "status": "queued",
            "result": None,
            "submitted_at": time.time(),
            "completed_at": None,
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = job
            self._queue.append(job_id)
        return job_id

    def get_job(self, job_id: str) -> dict | None:
        """Get job status and result."""
        job = self._jobs.get(job_id)
        if not job:
            return None
        # Don't expose raw image bytes in response
        return {k: v for k, v in job.items() if k != "image_bytes"}

    def list_jobs(self, limit: int = 20) -> list[dict]:
        """List recent jobs."""
        jobs = sorted(self._jobs.values(), key=lambda j: j["submitted_at"], reverse=True)
        return [{k: v for k, v in j.items() if k != "image_bytes"} for j in jobs[:limit]]

    def stitch_results(self, job_ids: list[str]) -> str:
        """Combine text results from multiple OCR jobs."""
        parts = []
        for jid in job_ids:
            job = self._jobs.get(jid)
            if job and job["status"] == "completed" and job["result"]:
                if isinstance(job["result"], str):
                    parts.append(job["result"])
                elif isinstance(job["result"], dict) and "text" in job["result"]:
                    parts.append(job["result"]["text"])
        return "\n---\n".join(parts)

    def _worker_loop(self):
        """Process jobs from the queue."""
        while self._running:
            job_id = None
            with self._lock:
                if self._queue:
                    job_id = self._queue.popleft()

            if not job_id:
                time.sleep(0.1)
                continue

            job = self._jobs.get(job_id)
            if not job:
                continue

            job["status"] = "processing"
            try:
                result = self._process_job(job)
                job["result"] = result
                job["status"] = "completed"
                job["completed_at"] = time.time()
            except Exception as e:
                job["error"] = str(e)
                job["status"] = "failed"
                job["completed_at"] = time.time()
                logger.error(f"OCR job {job_id} failed: {e}")

    def _process_job(self, job: dict):
        """Process a single OCR job."""
        img = job["image_bytes"]
        lang = job["lang"]

        if job["type"] == "text":
            return self.engine.extract_text_from_bytes(img)
        elif job["type"] == "confidence":
            return self.engine.extract_with_confidence(img, lang=lang)
        elif job["type"] == "regions":
            return self.engine.detect_text_regions(img)
        elif job["type"] == "multi_region":
            # Process multiple specified regions and stitch
            texts = []
            for region in job.get("regions", []):
                text = self.engine.extract_from_region(
                    img, region["x"], region["y"], region["width"], region["height"], lang)
                texts.append({"region": region, "text": text})
            return {"parts": texts, "text": " ".join(t["text"] for t in texts)}
        elif job["type"] == "layout":
            return self.engine.layout_analysis(img)
        elif job["type"] == "enhanced":
            return self.engine.enhanced_extract(img, lang=lang)
        else:
            return self.engine.extract_text_from_bytes(img)
