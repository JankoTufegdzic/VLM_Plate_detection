"""Wrap the Ollama VLM API for one- and two-stage plate recognition."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import httpx
import ollama

from src.utils import (
    load_image_as_base64,
    parse_plate_count_output,
    parse_structured_model_output,
)


ONE_STAGE_METHOD = "one_stage"
TWO_STAGE_METHOD = "two_stage_count_conditioned"
SUPPORTED_METHODS = {ONE_STAGE_METHOD, TWO_STAGE_METHOD}


def plate_list_schema(exact_count: int | None = None) -> dict[str, Any]:
    """Return the structured-output schema used for plate recognition."""
    plate_array: dict[str, Any] = {
        "type": "array",
        "items": {
            "anyOf": [
                {"type": "string"},
                {"type": "null"},
            ]
        },
    }
    if exact_count is not None:
        plate_array["minItems"] = exact_count
        plate_array["maxItems"] = exact_count

    return {
        "type": "object",
        "properties": {"plates": plate_array},
        "required": ["plates"],
        "additionalProperties": False,
    }


PLATE_COUNT_SCHEMA = {
    "type": "object",
    "properties": {
        "plate_count": {
            "type": "integer",
            "minimum": 0,
        }
    },
    "required": ["plate_count"],
    "additionalProperties": False,
}


class PlateDetector:
    """Run plate detection using one local Ollama VLM."""

    def __init__(
        self,
        model: str,
        prompt: str,
        count_prompt: str | None = None,
        count_conditioned_prompt: str | None = None,
        host: str = "http://localhost:11434",
        timeout: int = 120,
        context_size: int = 8192,
        max_image_dimension: int = 1920,
    ) -> None:
        self.model = model
        self.prompt = prompt
        self.count_prompt = count_prompt
        self.count_conditioned_prompt = count_conditioned_prompt
        self.client = ollama.Client(
            host=host,
            timeout=httpx.Timeout(timeout, connect=5.0),
        )
        self.context_size = context_size
        self.max_image_dimension = max_image_dimension

    def _chat(
        self,
        image_b64: str,
        prompt: str,
        output_schema: dict[str, Any],
    ) -> tuple[str, float]:
        """Send one structured VLM request and return raw JSON and latency."""
        start = time.perf_counter()
        response = self.client.chat(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                    "images": [image_b64],
                }
            ],
            think=False,
            format=output_schema,
            options={"num_ctx": self.context_size},
        )
        return response.message.content, time.perf_counter() - start

    @staticmethod
    def _is_fatal_response_error(exc: ollama.ResponseError) -> bool:
        """Return whether an Ollama response error makes the model unusable."""
        status_code = getattr(exc, "status_code", 0) or 0
        message = str(exc).lower()
        return (
            status_code >= 500
            or "unknown model architecture" in message
            or "error loading model" in message
        )

    def _empty_result(self, image_path: Path, method: str) -> dict:
        """Create a result record shared by both inference methods."""
        return {
            "filename": image_path.name,
            "model": self.model,
            "method": method,
            "raw_output": None,
            "plates": None,
            "predicted": None,
            "elapsed_seconds": None,
            "error": None,
            "fatal_error": False,
            "stage1_raw_output": None,
            "stage1_plate_count": None,
            "stage1_elapsed_seconds": None,
            "stage2_elapsed_seconds": None,
            "count_consistent": None,
        }

    def _detect_one_stage(self, image_b64: str, result: dict) -> None:
        """Populate *result* using the original joint count/read prompt."""
        raw_output, elapsed = self._chat(
            image_b64,
            self.prompt,
            plate_list_schema(),
        )
        result["raw_output"] = raw_output
        result["elapsed_seconds"] = round(elapsed, 3)
        plates, encoded_prediction = parse_structured_model_output(raw_output)
        result["plates"] = plates
        result["predicted"] = encoded_prediction

    def _detect_two_stage(self, image_b64: str, result: dict) -> None:
        """Populate *result* using count estimation followed by recognition."""
        if not self.count_prompt or not self.count_conditioned_prompt:
            raise ValueError(
                "Two-stage inference requires count_prompt and "
                "count_conditioned_prompt."
            )

        count_raw_output, count_elapsed = self._chat(
            image_b64,
            self.count_prompt,
            PLATE_COUNT_SCHEMA,
        )
        result["stage1_raw_output"] = count_raw_output
        result["stage1_elapsed_seconds"] = round(count_elapsed, 3)
        result["elapsed_seconds"] = round(count_elapsed, 3)
        try:
            predicted_count = parse_plate_count_output(count_raw_output)
        except ValueError as exc:
            raise ValueError(f"Stage 1 count failed: {exc}") from exc
        result["stage1_plate_count"] = predicted_count

        recognition_prompt = self.count_conditioned_prompt.replace(
            "{plate_count}",
            str(predicted_count),
        )
        raw_output, recognition_elapsed = self._chat(
            image_b64,
            recognition_prompt,
            plate_list_schema(exact_count=predicted_count),
        )
        result["raw_output"] = raw_output
        result["stage2_elapsed_seconds"] = round(recognition_elapsed, 3)
        result["elapsed_seconds"] = round(
            count_elapsed + recognition_elapsed,
            3,
        )
        try:
            plates, encoded_prediction = parse_structured_model_output(
                raw_output
            )
        except ValueError as exc:
            raise ValueError(f"Stage 2 recognition failed: {exc}") from exc
        result["plates"] = plates
        result["predicted"] = encoded_prediction
        result["count_consistent"] = len(plates) == predicted_count

    def detect(
        self,
        image_path: str | Path,
        method: str = ONE_STAGE_METHOD,
    ) -> dict:
        """
        Run one configured inference method and return a complete result row.

        Two-stage rows preserve the intermediate count, both raw responses,
        both stage latencies, and final output-count consistency.
        """
        image_path = Path(image_path)
        if method not in SUPPORTED_METHODS:
            supported = ", ".join(sorted(SUPPORTED_METHODS))
            raise ValueError(
                f"Unsupported inference method {method!r}; use {supported}."
            )
        result = self._empty_result(image_path, method)

        try:
            image_b64 = load_image_as_base64(
                image_path,
                max_dimension=self.max_image_dimension,
            )
            if method == ONE_STAGE_METHOD:
                self._detect_one_stage(image_b64, result)
            else:
                self._detect_two_stage(image_b64, result)
        except ollama.ResponseError as exc:
            result["error"] = str(exc)
            result["fatal_error"] = self._is_fatal_response_error(exc)
        except (httpx.TransportError, ConnectionError, TimeoutError) as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
            result["fatal_error"] = True
        except OSError as exc:
            # Image file errors affect only this sample, not the whole model.
            result["error"] = str(exc)
        except Exception as exc:  # noqa: BLE001 - keep the batch running
            result["error"] = f"Unexpected error: {exc}"

        return result
