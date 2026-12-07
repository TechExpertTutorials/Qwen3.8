import base64
import io
import json
import os
import re
from pathlib import Path
from openai import OpenAI
from PIL import Image

# --- Configuration (edit these values directly) ---
IMAGE_PATHS = [
    "utility1.jpg",
    "Document.jpg",
    "sample.jpg",
]
HINTS_DIR = Path("key_hints")
OUTPUT_DIR = Path("ocr_output")
MODEL_NAME = "qwen/qwen3.8-27b"  # OpenRouter model ID (no "openrouter:" prefix)
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")  # Set via env or paste key
MAX_IMAGE_SIDE = 1600
JPEG_QUALITY = 90
# ------------------------------------------------


def normalize_key(key: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", str(key).strip().lower()).strip("_")
    return cleaned


def build_prompt_for_image(image_path: Path, hints_dir: Path = HINTS_DIR) -> str:
    hint_file = hints_dir / f"{image_path.stem}.json"
    expected_keys_block = '{\n    "snake_case_key": "string or null"\n  }'

    if hint_file.exists():
        hint_data = json.loads(hint_file.read_text(encoding="utf-8"))
        raw_keys = hint_data.get("expected_key_values") or []
        keys = [normalize_key(k) for k in raw_keys if normalize_key(k)]
        if keys:
            lines = [f'    "{k}": "string or null"' for k in keys]
            expected_keys_block = "{\n" + ",\n".join(lines) + "\n  }"

    return f"""Extract structured data from this document image and return ONLY a single valid JSON object. Do not include markdown fences or commentary outside the JSON.

Use this exact schema:
{{
  "document_type": "string or null",
  "extracted_text": "string",
  "key_values": {expected_keys_block},
  "checkboxes_and_marks": ["string"],
  "tables": [
    [
      {{
        "<Printed Header Text>": "string"
      }}
    ]
  ],
  "notes_or_uncertainties": ["string"]
}}

Rules:
1. "key_values": Use ONLY the listed snake_case keys above. Do not invent new keys or rename them. If a field is not on the document, is blank, or is illegible, set its value to null. Copy present values verbatim.
2. Blank, unchecked, crossed-out, or illegible fields/ink: Set a key_values entry to null rather than guessing or inventing text. Note illegible ink, smudges, or crossed-out text in "notes_or_uncertainties".
3. "checkboxes_and_marks": List only boxes, circles, checkmarks, or stamps that are visibly selected/marked. Omit unchecked boxes unless the label explicitly states unchecked.
4. "tables": Extract tables and aligned multi-column line-item lists (such as receipt items or billing line items) as a list of tables, where each table is a list of row objects. Use the exact printed column header text from the image as each key (for example, "Charge" or "Service Period", NOT generic placeholders like "column_1" and NOT synonym replacements like "amount"). Only infer concise column names when a borderless list has no printed headers; keep sub-lines/modifiers in a "Modifier" or "modifier" field when present, use "" for blank cells, and stop before summary totals unless inside a bordered table. Use [] if there are no tables or line-item lists.
5. "extracted_text": Include the full readable text of the document in reading order, or "" if completely blank/illegible.
"""


def load_image_as_data_url(image_path: Path, max_side: int, quality: int) -> str:
    """Resize large images slightly to keep payloads compact while keeping OCR text crisp."""
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        w, h = img.size
        scale = min(max_side / max(w, h), 1.0)
        if scale < 1.0:
            img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        return f"data:image/jpeg;base64,{b64}"


def run_ocr_on_image(client: OpenAI, image_path: Path) -> str:
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    prompt = build_prompt_for_image(image_path, HINTS_DIR)
    data_url = load_image_as_data_url(image_path, MAX_IMAGE_SIDE, JPEG_QUALITY)

    response = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=0.0,
        max_tokens=4096,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    )
    return response.choices[0].message.content or ""


def strip_markdown_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*\n?", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\n?```\s*$", "", cleaned)
    return cleaned.strip()


def save_json_output(raw_text: str, out_file: Path) -> str:
    cleaned = strip_markdown_fences(raw_text)
    try:
        parsed = json.loads(cleaned)
        formatted = json.dumps(parsed, indent=2, ensure_ascii=False)
    except json.JSONDecodeError:
        # Fallback: save raw text with a .txt suffix so nothing is lost if output isn't valid JSON
        fallback_file = out_file.with_suffix(".txt")
        fallback_file.write_text(raw_text, encoding="utf-8")
        print(f"[warn] Invalid JSON for {out_file.stem}; saved raw output to {fallback_file}")
        return raw_text

    out_file.write_text(formatted + "\n", encoding="utf-8")
    return formatted


def run_batch_ocr(
    image_paths: list[str],
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, str]:
    if not OPENROUTER_API_KEY:
        raise ValueError("Set the OPENROUTER_API_KEY environment variable or fill it in.")

    output_dir.mkdir(parents=True, exist_ok=True)
    client = OpenAI(base_url=OPENROUTER_BASE_URL, api_key=OPENROUTER_API_KEY)
    results: dict[str, str] = {}

    for raw_path in image_paths:
        img_path = Path(raw_path)
        out_file = output_dir / f"{img_path.stem}.json"

        print(f"=== {img_path.name} ===")
        raw_output = run_ocr_on_image(client, img_path)
        formatted = save_json_output(raw_output, out_file)

        results[str(img_path)] = formatted
        print(formatted)
        print(f"[saved -> {out_file}]\n")

    return results


if __name__ == "__main__":
    run_batch_ocr(IMAGE_PATHS, OUTPUT_DIR)