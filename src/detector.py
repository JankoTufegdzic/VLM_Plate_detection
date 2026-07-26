"""Detector module – wraps Ollama VLM API for plate-text extraction."""

from __future__ import annotations

import time
from pathlib import Path

import ollama

from src.utils import load_image_as_base64


class PlateDetector:
    """Run plate detection using a single Ollama VLM model."""

    def __init__(self, model: str, prompt: str, host: str = "http://localhost:11434", timeout: int = 120) -> None:
        self.model = model
        self.prompt = prompt
        self.client = ollama.Client(host=host, timeout=timeout)

    def detect(self, image_path: str | Path) -> dict:
        """
        Send *image_path* to the model and return a result dict with keys:
        ``filename``, ``model``, ``predicted``, ``elapsed_seconds``, ``error``.
        """
        image_path = Path(image_path)
        result = {
            "filename": image_path.name,
            "model": self.model,
            "predicted": None,
            "elapsed_seconds": None,
            "error": None,
        }

        try:
            image_b64 = load_image_as_base64(image_path)
            start = time.perf_counter()
            response = self.client.chat(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": self.prompt,
                        "images": [image_b64],
                    }
                ],
            )
            elapsed = time.perf_counter() - start
            result["predicted"] = response.message.content.strip()
            result["elapsed_seconds"] = round(elapsed, 3)
        except (ollama.ResponseError, ConnectionError, TimeoutError, OSError) as exc:
            result["error"] = str(exc)
        except Exception as exc:  # noqa: BLE001 — catch-all so one bad image never stops the run
            result["error"] = f"Unexpected error: {exc}"

        return result
