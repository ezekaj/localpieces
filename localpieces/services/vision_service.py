"""Vision service - OCR + computer vision + code detection pipeline.

Integrates: OCR, OpenCV, tree-sitter, pattern matching, event bus, profiler.
When OCR extracts text, it auto-detects code, runs analysis, and stores enriched assets.
"""
from __future__ import annotations
import logging
import time
from localpieces.core.ocr import OCREngine
from localpieces.core.vision import VisionEngine
from localpieces.services.asset_service import AssetService

logger = logging.getLogger(__name__)


class VisionService:
    """OCR and computer vision processing pipeline with code detection."""

    def __init__(self, asset_service: AssetService):
        self.ocr = OCREngine()
        self.vision = VisionEngine()
        self.assets = asset_service

        # Wired by main.py
        self.event_bus = None
        self.profiler = None

    def process_image(self, image_bytes: bytes, filename: str = "") -> dict:
        """Extract text from image, detect code, analyze, and store as asset.

        Pipeline:
        1. OCR text extraction with preprocessing
        2. Image info extraction
        3. Code language detection on OCR output
        4. Store as asset (triggers full pipeline: tree-sitter, patterns, embed, FLANN)
        5. Emit event + profile
        """
        t0 = time.perf_counter()

        text = self.ocr.extract_text_from_bytes(image_bytes)
        info = self.vision.get_image_info(image_bytes)

        result = {
            "text": text,
            "filename": filename,
            "ocr_available": self.ocr.available,
            "char_count": len(text),
            "image_info": info,
            "asset": None,
            "detected_language": None,
            "is_code": False,
        }

        if text and not text.startswith("[OCR"):
            # Detect if the OCR output looks like code
            from localpieces.core.code_intel import CodeIntelligence
            ci = CodeIntelligence()
            detected_lang = ci.detect_language(text)
            is_code = detected_lang not in ("plain_text", "markdown", "")

            result["detected_language"] = detected_lang
            result["is_code"] = is_code

            # Create asset through the full pipeline
            # AssetService.create_asset auto-runs tree-sitter, patterns, embed, FLANN
            asset = self.assets.create_asset(
                content=text,
                title=f"OCR: {filename}" if filename else "OCR capture",
                language=detected_lang if is_code else "plain_text",
                asset_type="code" if is_code else "image",
                tags=["ocr", "vision"] + (["code-from-image"] if is_code else []),
            )
            result["asset"] = asset

            # Include analysis from asset creation
            if asset and "analysis" in asset:
                result["analysis"] = asset["analysis"]
            if asset and "security_issues" in asset:
                result["security_issues"] = asset["security_issues"]

        elapsed_ms = (time.perf_counter() - t0) * 1000

        if self.event_bus:
            self.event_bus.emit("ocr_completed", {
                "filename": filename,
                "char_count": len(text),
                "is_code": result["is_code"],
                "detected_language": result["detected_language"],
                "has_asset": result["asset"] is not None,
                "elapsed_ms": round(elapsed_ms, 1),
            })

        if self.profiler:
            self.profiler.record("ocr_process", elapsed_ms, {
                "filename": filename, "char_count": len(text),
                "is_code": result["is_code"],
            })

        return result

    def ocr_with_confidence(self, image_bytes: bytes) -> dict:
        """OCR with per-word confidence scores."""
        t0 = time.perf_counter()
        words = self.ocr.extract_with_confidence(image_bytes)
        full_text = " ".join(w["text"] for w in words)
        avg_conf = sum(w["confidence"] for w in words) / max(len(words), 1)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        if self.profiler:
            self.profiler.record("ocr_confidence", elapsed_ms, {"words": len(words)})

        return {
            "text": full_text,
            "words": words,
            "word_count": len(words),
            "avg_confidence": round(avg_conf, 1),
        }

    def detect_text_regions(self, image_bytes: bytes) -> list[dict]:
        """Detect text regions in image."""
        return self.ocr.detect_text_regions(image_bytes)

    def detect_faces(self, image_bytes: bytes) -> dict:
        """Detect faces in image."""
        t0 = time.perf_counter()
        faces = self.vision.detect_faces(image_bytes)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        if self.event_bus:
            self.event_bus.emit("vision_faces", {"count": len(faces), "elapsed_ms": round(elapsed_ms, 1)})
        if self.profiler:
            self.profiler.record("face_detection", elapsed_ms, {"count": len(faces)})

        return {"faces": faces, "count": len(faces)}

    def detect_qr(self, image_bytes: bytes) -> dict:
        """Detect QR codes / barcodes."""
        t0 = time.perf_counter()
        codes = self.vision.detect_qr_barcode(image_bytes)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        if self.event_bus:
            self.event_bus.emit("vision_qr", {"count": len(codes), "elapsed_ms": round(elapsed_ms, 1)})
        if self.profiler:
            self.profiler.record("qr_detection", elapsed_ms, {"count": len(codes)})

        return {"codes": codes, "count": len(codes)}

    def image_features(self, image_bytes: bytes) -> dict:
        """Compute SIFT features."""
        t0 = time.perf_counter()
        result = self.vision.compute_features(image_bytes)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        if self.profiler:
            self.profiler.record("sift_features", elapsed_ms)
        return result

    def compare_images(self, image1_bytes: bytes, image2_bytes: bytes) -> dict:
        """Compare two images."""
        similarity = self.vision.compare_images(image1_bytes, image2_bytes)
        return {"similarity": round(similarity, 4)}

    def detect_aruco(self, image_bytes: bytes) -> dict:
        """Detect ArUco markers in image."""
        markers = self.vision.detect_aruco(image_bytes)
        return {"markers": markers, "count": len(markers)}

    def convert_to_webp(self, image_bytes: bytes, quality: int = 80) -> bytes | None:
        """Convert image to WebP."""
        return self.vision.convert_to_webp(image_bytes, quality=quality)

    def convert_from_webp(self, webp_bytes: bytes, target_format: str = "PNG") -> bytes | None:
        """Convert from WebP to another format."""
        return self.vision.convert_from_webp(webp_bytes, target_format=target_format)

    def get_status(self) -> dict:
        return {
            "ocr_available": self.ocr.available,
            "vision_available": self.vision.available,
        }
