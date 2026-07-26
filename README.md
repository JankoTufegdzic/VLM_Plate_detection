# VLM Plate Detection — Model Comparison

Compare Ollama vision-language models on Serbian license plate recognition.

**Models evaluated:**
- `qwen3-vl:8b`
- `gemma3:4b`
- `minicpm-v:8b`
- `llama3.2-vision:11b`

---

## Project Structure

```
VLM__Plate_detection/
├── config.yaml              # Models, prompt, paths
├── run_detection.py         # Run all models over all plate images
├── run_comparison.py        # Aggregate results and print comparison table
├── src/
│   ├── detector.py          # Ollama VLM wrapper
│   ├── evaluator.py         # Metrics (exact match, CER, timing)
│   └── utils.py             # Image I/O, JSON helpers
├── data/
│   ├── plates/              # Put plate images here (JPEG/PNG)
│   └── ground_truth.json    # Ground-truth plate texts
└── results/                 # Auto-created; stores raw_results.json and summary
```

---

## Prerequisites

1. **Ollama** installed and running locally (`http://localhost:11434`).
2. Pull the required models:
   ```bash
   ollama pull qwen3-vl:8b
   ollama pull gemma3:4b
   ollama pull minicpm-v:8b
   ollama pull llama3.2-vision:11b
   ```
3. Python 3.10+ and dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## Setup — Adding Your Dataset

1. Copy Serbian plate images (JPEG or PNG) into `data/plates/`.
2. Edit `data/ground_truth.json` to list every image and its true plate text:
   ```json
   {
     "plates": [
       { "filename": "plate_001.jpg", "text": "BG 123-AB" },
       { "filename": "plate_002.jpg", "text": "NS 456-CD" }
     ]
   }
   ```

---

## Running

### Step 1 — Detect plates with all models

```bash
python run_detection.py
```

Options:
```
--config      Path to config YAML (default: config.yaml)
--images-dir  Override images directory
--output      Override output JSON path
--models      Run only specific models, e.g. --models qwen3-vl:8b gemma3:4b
```

Results are written to `results/raw_results.json`.

### Step 2 — Compare and evaluate

```bash
python run_comparison.py
```

Prints a sorted comparison table and a per-image breakdown, and saves
`results/evaluation_summary.json`.

---

## Metrics

| Metric | Description |
|--------|-------------|
| **Exact Match** | Fraction of plates predicted character-for-character correctly (case-insensitive, ignoring spaces/hyphens). |
| **Mean CER** | Mean Character Error Rate (Levenshtein distance / reference length). Lower is better. |
| **Avg Time (s)** | Average inference time per image for each model. |

---

## Serbian Plate Format

Standard Serbian plates follow the pattern `XX NNN-LL`:
- `XX` – two-letter city code (e.g. `BG` for Belgrade, `NS` for Novi Sad)
- `NNN` – three digits
- `LL` – two letters

Example: `BG 123-AB`

---

## Configuration

Edit `config.yaml` to change the models, prompt, paths, or Ollama host/timeout:

```yaml
models:
  - qwen3-vl:8b
  - gemma3:4b
  - minicpm-v:8b
  - llama3.2-vision:11b

prompt: |
  You are a license plate recognition system. Look at this image and read the
  license plate text exactly as it appears.
  Reply with ONLY the plate text (e.g. "BG 123-AB"). Do not include any
  explanation or extra words.
  If you cannot read the plate, reply with "UNREADABLE".

ollama:
  host: http://localhost:11434
  timeout: 120
```
