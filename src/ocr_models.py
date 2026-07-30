"""Recognition-only OCR adapters for YOLO license-plate crops."""

from __future__ import annotations

import math
import os
import shutil
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from src.utils import normalize_registration_text


ALPHANUMERIC_ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


@dataclass
class OCRPrediction:
    """One OCR prediction in a backend-independent representation."""

    text: str | None
    confidence: float | None
    raw_text: str | None
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def clean_ocr_text(value: Any) -> str | None:
    """Normalize OCR output to the registration format used by the evaluator."""
    normalized = normalize_registration_text(
        None if value is None else str(value)
    )
    return normalized or None


def _finite_confidence(value: Any) -> float | None:
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(confidence):
        return None
    return max(0.0, min(1.0, confidence))


def _mean_confidence(values: Iterable[Any]) -> float | None:
    cleaned = [
        confidence
        for value in values
        if (confidence := _finite_confidence(value)) is not None
    ]
    return statistics.fmean(cleaned) if cleaned else None


class OCRBackend:
    """Small interface shared by all recognition-only backends."""

    backend_id = "base"
    display_name = "OCR"

    def recognize(self, image_paths: list[Path]) -> list[OCRPrediction]:
        raise NotImplementedError

    def metadata(self) -> dict[str, Any]:
        return {
            "backend_id": self.backend_id,
            "display_name": self.display_name,
        }


class FastPlateOCRBackend(OCRBackend):
    backend_id = "fastplateocr_cct_s_v2_global"
    display_name = "FastPlateOCR cct-s-v2-global-model"

    def __init__(
        self,
        model_assets_dir: str | Path,
        *,
        device: str = "auto",
    ) -> None:
        from fast_plate_ocr import LicensePlateRecognizer
        from fast_plate_ocr.inference.hub import download_model

        self.model_assets_dir = Path(model_assets_dir)
        self.model_assets_dir.mkdir(parents=True, exist_ok=True)
        model_path, config_path = download_model(
            "cct-s-v2-global-model",
            save_directory=self.model_assets_dir,
        )
        self.model_path = Path(model_path)
        self.config_path = Path(config_path)
        self.device = device
        self.recognizer = LicensePlateRecognizer(
            onnx_model_path=self.model_path,
            plate_config_path=self.config_path,
            device=device,
        )

    def recognize(self, image_paths: list[Path]) -> list[OCRPrediction]:
        if not image_paths:
            return []
        try:
            # The library's path loader uses OpenCV, which cannot decode some
            # Unicode Windows paths. PIL-loaded RGB arrays keep those Serbian
            # filenames fully supported and are an official input type.
            images: list[np.ndarray] = []
            for image_path in image_paths:
                with Image.open(image_path) as source:
                    images.append(np.asarray(source.convert("RGB")))
            raw_predictions = self.recognizer.run(
                images,
                return_confidence=True,
            )
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            return [
                OCRPrediction(None, None, None, message)
                for _path in image_paths
            ]

        output: list[OCRPrediction] = []
        for prediction in raw_predictions:
            raw_text = getattr(prediction, "plate", None)
            probabilities = getattr(prediction, "char_probs", None)
            confidence = (
                _mean_confidence(np.asarray(probabilities).reshape(-1))
                if probabilities is not None
                else None
            )
            output.append(
                OCRPrediction(
                    text=clean_ocr_text(raw_text),
                    confidence=confidence,
                    raw_text=None if raw_text is None else str(raw_text),
                )
            )
        return _pad_predictions(output, len(image_paths))

    def metadata(self) -> dict[str, Any]:
        return {
            **super().metadata(),
            "library": "fast-plate-ocr",
            "model": "cct-s-v2-global-model",
            "device": self.device,
            "model_path": str(self.model_path.resolve()),
            "config_path": str(self.config_path.resolve()),
        }


class PaddleOCRBackend(OCRBackend):
    backend_id = "paddleocr_en_ppocrv5_mobile_rec"
    display_name = "PaddleOCR en_PP-OCRv5_mobile_rec"

    def __init__(
        self,
        model_assets_dir: str | Path,
        *,
        device: str = "cpu",
        engine: str = "onnxruntime",
    ) -> None:
        self.model_assets_dir = Path(model_assets_dir)
        self.model_assets_dir.mkdir(parents=True, exist_ok=True)
        os.environ["PADDLE_PDX_CACHE_HOME"] = str(
            self.model_assets_dir.resolve()
        )
        os.environ.setdefault("PADDLE_PDX_MODEL_SOURCE", "BOS")
        os.environ.setdefault(
            "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True"
        )
        os.environ.setdefault(
            "PADDLE_PDX_LOCAL_FONT_FILE_PATH",
            "C:/Windows/Fonts/arial.ttf",
        )

        from paddleocr import TextRecognition

        self.device = device
        self.engine = engine
        self.recognizer = TextRecognition(
            model_name="en_PP-OCRv5_mobile_rec",
            engine=engine,
            device=device,
        )

    def recognize(self, image_paths: list[Path]) -> list[OCRPrediction]:
        if not image_paths:
            return []
        try:
            raw_predictions = list(
                self.recognizer.predict(
                    input=[str(path) for path in image_paths],
                    batch_size=len(image_paths),
                )
            )
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            return [
                OCRPrediction(None, None, None, message)
                for _path in image_paths
            ]

        output: list[OCRPrediction] = []
        for prediction in raw_predictions:
            try:
                raw_text = prediction.get("rec_text")
                raw_confidence = prediction.get("rec_score")
            except AttributeError:
                raw_text = prediction["rec_text"]
                raw_confidence = prediction["rec_score"]
            output.append(
                OCRPrediction(
                    text=clean_ocr_text(raw_text),
                    confidence=_finite_confidence(raw_confidence),
                    raw_text=None if raw_text is None else str(raw_text),
                )
            )
        return _pad_predictions(output, len(image_paths))

    def metadata(self) -> dict[str, Any]:
        return {
            **super().metadata(),
            "library": "paddleocr",
            "model": "en_PP-OCRv5_mobile_rec",
            "device": self.device,
            "engine": self.engine,
            "model_cache": str(self.model_assets_dir.resolve()),
        }


class EasyOCRBackend(OCRBackend):
    backend_id = "easyocr_english"
    display_name = "EasyOCR English recognition model"

    def __init__(
        self,
        model_assets_dir: str | Path,
        *,
        gpu: bool | str = True,
    ) -> None:
        import easyocr

        self.model_assets_dir = Path(model_assets_dir)
        self.model_assets_dir.mkdir(parents=True, exist_ok=True)
        self.gpu = gpu
        self.recognizer = easyocr.Reader(
            ["en"],
            gpu=gpu,
            model_storage_directory=str(self.model_assets_dir),
            detector=False,
            recognizer=True,
            download_enabled=True,
            verbose=False,
        )

    def recognize(self, image_paths: list[Path]) -> list[OCRPrediction]:
        output: list[OCRPrediction] = []
        for image_path in image_paths:
            try:
                with Image.open(image_path) as source:
                    gray = np.asarray(source.convert("L"))
                height, width = gray.shape[:2]
                predictions = self.recognizer.recognize(
                    gray,
                    horizontal_list=[[0, width, 0, height]],
                    free_list=[],
                    decoder="greedy",
                    batch_size=1,
                    workers=0,
                    allowlist=ALPHANUMERIC_ALLOWLIST,
                    detail=1,
                    paragraph=False,
                    reformat=False,
                )
                if predictions:
                    _box, raw_text, raw_confidence = predictions[0]
                    output.append(
                        OCRPrediction(
                            text=clean_ocr_text(raw_text),
                            confidence=_finite_confidence(raw_confidence),
                            raw_text=str(raw_text),
                        )
                    )
                else:
                    output.append(OCRPrediction(None, None, None))
            except Exception as exc:
                output.append(
                    OCRPrediction(
                        None,
                        None,
                        None,
                        f"{type(exc).__name__}: {exc}",
                    )
                )
        return output

    def metadata(self) -> dict[str, Any]:
        return {
            **super().metadata(),
            "library": "easyocr",
            "languages": ["en"],
            "recognition_network": getattr(
                self.recognizer, "model_lang", "english"
            ),
            "gpu": self.gpu,
            "model_cache": str(self.model_assets_dir.resolve()),
        }


class TesseractBackend(OCRBackend):
    backend_id = "tesseract5_lstm_eng_best"
    display_name = "Tesseract 5 LSTM English tessdata_best"

    def __init__(
        self,
        model_assets_dir: str | Path,
        *,
        executable: str | Path | None = None,
    ) -> None:
        import pytesseract

        self.pytesseract = pytesseract
        self.model_assets_dir = Path(model_assets_dir)
        self.tessdata_dir = self.model_assets_dir / "tessdata"
        self.executable = _find_tesseract_executable(executable)
        pytesseract.pytesseract.tesseract_cmd = str(self.executable)
        if not (self.tessdata_dir / "eng.traineddata").is_file():
            raise FileNotFoundError(
                "Missing tessdata_best English model at "
                f"{self.tessdata_dir / 'eng.traineddata'}"
            )
        self.config = (
            '--oem 1 --psm 7 '
            f"--tessdata-dir {self.tessdata_dir.resolve()} "
            f"-c tessedit_char_whitelist={ALPHANUMERIC_ALLOWLIST}"
        )

    def recognize(self, image_paths: list[Path]) -> list[OCRPrediction]:
        output: list[OCRPrediction] = []
        for image_path in image_paths:
            try:
                prepared = _prepare_tesseract_image(image_path)
                data = self.pytesseract.image_to_data(
                    prepared,
                    lang="eng",
                    config=self.config,
                    output_type=self.pytesseract.Output.DICT,
                )
                words: list[str] = []
                confidences: list[float] = []
                for raw_word, raw_confidence in zip(
                    data.get("text", []),
                    data.get("conf", []),
                ):
                    word = str(raw_word).strip()
                    try:
                        confidence = float(raw_confidence)
                    except (TypeError, ValueError):
                        confidence = -1.0
                    if word:
                        words.append(word)
                    if confidence >= 0:
                        confidences.append(confidence / 100.0)
                raw_text = "".join(words) or None
                output.append(
                    OCRPrediction(
                        text=clean_ocr_text(raw_text),
                        confidence=_mean_confidence(confidences),
                        raw_text=raw_text,
                    )
                )
            except Exception as exc:
                output.append(
                    OCRPrediction(
                        None,
                        None,
                        None,
                        f"{type(exc).__name__}: {exc}",
                    )
                )
        return output

    def metadata(self) -> dict[str, Any]:
        try:
            version = str(self.pytesseract.get_tesseract_version())
        except Exception:
            version = None
        return {
            **super().metadata(),
            "library": "tesseract",
            "model": "tessdata_best/eng.traineddata",
            "version": version,
            "executable": str(self.executable.resolve()),
            "tessdata_dir": str(self.tessdata_dir.resolve()),
            "oem": 1,
            "psm": 7,
            "allowlist": ALPHANUMERIC_ALLOWLIST,
        }


def _prepare_tesseract_image(image_path: Path) -> Image.Image:
    """Apply deterministic, plate-friendly preprocessing for Tesseract."""
    with Image.open(image_path) as source:
        image = source.convert("L")
    target_height = 128
    if image.height < target_height:
        scale = target_height / max(1, image.height)
        image = image.resize(
            (max(1, round(image.width * scale)), target_height),
            Image.Resampling.LANCZOS,
        )
    image = ImageOps.autocontrast(image, cutoff=1)
    image = ImageEnhance.Contrast(image).enhance(1.35)
    return image.filter(ImageFilter.SHARPEN)


def _find_tesseract_executable(
    explicit_path: str | Path | None,
) -> Path:
    candidates: list[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    found = shutil.which("tesseract")
    if found:
        candidates.append(Path(found))
    candidates.extend(
        [
            Path("C:/Program Files/Tesseract-OCR/tesseract.exe"),
            Path("C:/Program Files (x86)/Tesseract-OCR/tesseract.exe"),
        ]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "Tesseract executable was not found. Install Tesseract 5 or set "
        "ocr.tesseract_executable in yolo_ocr_config.yaml."
    )


def _pad_predictions(
    predictions: list[OCRPrediction],
    expected: int,
) -> list[OCRPrediction]:
    """Make backend cardinality failures explicit without losing detections."""
    if len(predictions) > expected:
        return predictions[:expected]
    if len(predictions) < expected:
        missing = expected - len(predictions)
        predictions.extend(
            OCRPrediction(
                None,
                None,
                None,
                "OCR backend returned fewer results than input crops",
            )
            for _index in range(missing)
        )
    return predictions


def build_backend(
    backend_id: str,
    model_assets_root: str | Path,
    config: dict[str, Any],
) -> OCRBackend:
    """Instantiate one OCR adapter from its stable ID."""
    root = Path(model_assets_root)
    if backend_id == FastPlateOCRBackend.backend_id:
        return FastPlateOCRBackend(
            root / backend_id,
            device=str(config.get("fastplateocr_device", "auto")),
        )
    if backend_id == PaddleOCRBackend.backend_id:
        return PaddleOCRBackend(
            root / backend_id,
            device=str(config.get("paddleocr_device", "cpu")),
            engine=str(config.get("paddleocr_engine", "onnxruntime")),
        )
    if backend_id == EasyOCRBackend.backend_id:
        gpu_value: bool | str = config.get("easyocr_gpu", True)
        return EasyOCRBackend(root / backend_id, gpu=gpu_value)
    if backend_id == TesseractBackend.backend_id:
        return TesseractBackend(
            root / "tesseract",
            executable=config.get("tesseract_executable"),
        )
    raise ValueError(f"Unknown OCR backend: {backend_id}")


OCR_BACKENDS = [
    FastPlateOCRBackend.backend_id,
    PaddleOCRBackend.backend_id,
    EasyOCRBackend.backend_id,
    TesseractBackend.backend_id,
]
