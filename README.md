# Reels Classifier (OpenCV + Vision LLMs)

Automatically sort downloaded reels (`.mp4`, `.mov`, `.mkv`, `.webm`) and images (`.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, `.avif`, `.heic`) into `Study`, `Fashion`, `Exercise`, or `Other` subfolders using **OpenCV** and **Gemini 2.5 Flash** (or OpenAI, Anthropic, OpenRouter, Groq, or any OpenAI-compatible vision model).

Instead of uploading or processing entire videos locally, this tool grabs 3 representative frames per video (1st frame at 0%, 50%, and 85% at 768px) or 1 frame per image (512px) in small batches.

## Features

- **Videos & Images**: Supports `.mp4`, `.mov`, `.mkv`, `.webm` videos plus `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, `.avif`, and `.heic` images.
- **3-Frame Video Sampling**: Extracts 3 frames per video (0%, 50%, 85%, max 768px) upfront—plus 1 frame per image (max 512px)—to avoid single-frame misclassifications.
- **Batched & Parallel**: Groups uncached items into batches (default 5) and runs frame extraction and API calls concurrently (`--workers 3`) with a shared rate limiter.
- **Structured JSON Output**: Uses Gemini `response_schema` and a tight `max_output_tokens` cap for reliable category, topic, and confidence parsing.
- **SHA-256 Deduplication**: Hashes root-folder files upfront to reuse classifications for identical files under different names (flagging duplicates or skipping them with `--skip-duplicates`).
- **Creator & Topic Memory**: Tracks per-creator category counts and `Other` topics in `.creator_cache.json` (saved atomically and incrementally), locking a creator only after 2 matching videos and unlocking/overriding if they post mixed content.
- **Automatic Category Discovery**: Temporarily indexes `Other` media by topic (e.g., `Other: Cooking`). When multiple items share a topic at the end of a run, it creates a dedicated folder, moves them out of `Other/`, remembers the new category for future runs, and cleans up the temporary index.
- **Multi-Provider API Keys**: Supports Google Gemini (`GEMINI_API_KEY`), OpenAI (`OPENAI_API_KEY`), Anthropic (`ANTHROPIC_API_KEY`), OpenRouter (`OPENROUTER_API_KEY`), Groq (`GROQ_API_KEY`), or any OpenAI-compatible `--base-url`.
- **Interactive Rate-Limit Fallback**: If a model hits rate limits after retries, displays a numbered list of free-tier Gemini Flash models (`gemini-2.5-flash`, `gemini-2.5-flash-lite`, `gemini-2.0-flash`, `gemini-2.0-flash-lite`, plus any additional Flash models available on your API key) or lets you enter any custom model ID (including from another configured provider) and continue without losing progress.
- **Persistent Settings & Startup Menu**: Remembers your last-used settings (source/dest folders, provider, model, `--min-new-category`, etc.) in `.classifier_config.json`. On interactive startup, shows your current settings and lets you start, change settings, or manage categories (`rename`, `combine`, `remove`, `add`, `edit hint`—persisting aliases and optional short AI hints in `.creator_cache.json` so future sorts follow your edits). Use `-y` / `--yes` to skip the menu.
- **Safe File Handling**: Automatically creates category subfolders, avoids overwriting duplicate filenames (`reel (1).mp4`), and supports `--dry-run` to preview before moving.

## Prerequisites

- Python 3.10+
- An API key for at least one supported provider:
  - **Google Gemini** (free tier available at [Google AI Studio](https://aistudio.google.com/)) — default
  - Or **OpenAI**, **Anthropic**, **OpenRouter**, **Groq**, or a custom OpenAI-compatible endpoint

## Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-username>/reels-classifier.git
   cd reels-classifier
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure your API key(s)**
   Copy `.env.example` to `.env` and paste your key(s):
   ```bash
   cp .env.example .env
   ```
   ```env
   GEMINI_API_KEY=your_google_ai_studio_api_key_here
   # Optional: other company API keys
   # OPENAI_API_KEY=
   # ANTHROPIC_API_KEY=
   # OPENROUTER_API_KEY=
   # GROQ_API_KEY=
   ```
   > `.env` is listed in `.gitignore`, so your API keys will never be committed to GitHub.

## Where to Keep Your Reels & Images

By default, keep your reels and image files directly inside your `Downloads` folder (`~/Downloads`). Running the script will create `Study/`, `Fashion/`, `Exercise/`, and `Other/` subfolders right there and move each file into its matching folder.

If you store them somewhere else, pass `--source "path/to/your/folder"` (and optionally `--dest "path/to/sorted"`).

## Usage

**Preview classifications without moving any files (`--dry-run`):**
```bash
python classify_reels.py --dry-run
```

**Classify and move videos and images in your `Downloads` folder:**
```bash
python classify_reels.py
```

**Use a custom source or destination folder:**
```bash
python classify_reels.py --source "C:\Users\You\Downloads\Reels" --dest "C:\Users\You\Videos\Sorted"
```

**List selectable Gemini Flash models and other provider defaults:**
```bash
python classify_reels.py --list-models
```

**Use another Gemini Flash model or another provider:**
```bash
python classify_reels.py --model gemini-2.5-flash-lite
python classify_reels.py --provider openai --model gpt-4o-mini
```

**Show all available CLI flags:**
```bash
python classify_reels.py --help
```

### CLI Options

| Flag | Default | Description |
| --- | --- | --- |
| `-h`, `--help` | — | Show all available flags and exit |
| `-s`, `--source` | `~/Downloads` | Folder containing reels and images |
| `-d`, `--dest` | Same as `--source` | Root folder where `Study/`, `Fashion/`, `Exercise/`, `Other/` are created |
| `--provider` | `auto` | Provider (`auto`, `gemini`, `openai`, `anthropic`, `openrouter`, `groq`, `openai-compatible`) |
| `--model` | Provider default | Model ID (e.g. `gemini-2.5-flash`, `gpt-4o-mini`, `claude-3-5-haiku-latest`) |
| `--dry-run` | `False` | Classify files without moving them |
| `--delay` | `0.5` | Minimum seconds between API calls |
| `--batch-size` | `5` | Number of items per Gemini batch request |
| `--workers` | `3` | Number of parallel worker threads |
| `--skip-duplicates` | `False` | Skip moving SHA-256 duplicate files |
| `--min-new-category` | `2` | Minimum matching `Other` items required to create a new category folder |
| `--api-key` | From `.env` / env | API key override for the selected provider |
| `--openai-api-key` | From `.env` / env | OpenAI API key override (`OPENAI_API_KEY`) |
| `--anthropic-api-key` | From `.env` / env | Anthropic API key override (`ANTHROPIC_API_KEY`) |
| `--openrouter-api-key` | From `.env` / env | OpenRouter API key override (`OPENROUTER_API_KEY`) |
| `--groq-api-key` | From `.env` / env | Groq API key override (`GROQ_API_KEY`) |
| `--base-url` | `None` | Custom OpenAI-compatible base URL |
| `--list-models` | `False` | List selectable Gemini Flash models (and other provider defaults) and exit |
| `-y`, `--yes` | `False` | Skip the interactive startup menu and start immediately with remembered settings |
| `--no-cache` | `False` | Disable creator-based auto-classification cache |

## Running Tests

```bash
python -m unittest -v test_classify_reels.py
```
