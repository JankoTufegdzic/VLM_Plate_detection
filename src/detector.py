"""Detector module – wraps Ollama VLM API for plate-text extraction."""

from __future__ import annotations

import time
from pathlib import Path

import httpx
import ollama

from src.utils import load_image_as_base64, parse_structured_model_output


class PlateDetector:
    """Run plate detection using a single Ollama VLM model."""

    def __init__(
        self,
        model: str,
        prompt: str,
        host: str = "http://localhost:11434",
        timeout: int = 120,
        context_size: int = 8192,
        max_image_dimension: int = 1920,
    ) -> None:
        self.model = model
        self.prompt = prompt
        self.client = ollama.Client(
            host=host,
            timeout=httpx.Timeout(timeout, connect=5.0),
        )
        self.context_size = context_size
        self.max_image_dimension = max_image_dimension

    def detect(self, image_path: str | Path) -> dict:
        """
        Send *image_path* to the model and return a result dict with keys:
        ``filename``, ``model``, ``raw_output``, ``predicted``,
        ``elapsed_seconds``, and ``error``.
        """
        image_path = Path(image_path)
        result = {
            "filename": image_path.name,
            "model": self.model,
            "raw_output": None,
            "plates": None,
            "predicted": None,
            "elapsed_seconds": None,
            "error": None,
            "fatal_error": False,
        }

        try:
            image_b64 = load_image_as_base64(
                image_path,
                max_dimension=self.max_image_dimension,
            )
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
                think=False,
                format={
                    "type": "object",
                    "properties": {
                        "plates": {
                            "type": "array",
                            "items": {
                                "anyOf": [
                                    {"type": "string"},
                                    {"type": "null"},
                                ]
                            },
                        }
                    },
                    "required": ["plates"],
                    "additionalProperties": False,
                },
                options={"num_ctx": self.context_size},
            )
            elapsed = time.perf_counter() - start
            result["raw_output"] = response.message.content
            result["elapsed_seconds"] = round(elapsed, 3)
            plates, encoded_prediction = parse_structured_model_output(
                response.message.content
            )
            result["plates"] = plates
            result["predicted"] = encoded_prediction
        except ollama.ResponseError as exc:
            result["error"] = str(exc)
            status_code = getattr(exc, "status_code", 0) or 0
            result["fatal_error"] = (
                status_code >= 500
                or "unknown model architecture" in str(exc).lower()
                or "error loading model" in str(exc).lower()
            )
        except (httpx.TransportError, ConnectionError, TimeoutError) as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
            result["fatal_error"] = True
        except OSError as exc:
            # Image file errors affect only this sample, not the whole model.
            result["error"] = str(exc)
        except Exception as exc:  # noqa: BLE001 — catch-all so one bad image never stops the run
            result["error"] = f"Unexpected error: {exc}"

        return result
