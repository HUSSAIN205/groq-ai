# Groq AI Python Client

A local Python CLI script for running chat completions with the [Groq](https://groq.com/) API, adapted from the original Google Colab notebook (`Untitled0.ipynb`).

## Project Structure

- `main.py` — Local Python CLI script supporting custom prompts, models, system instructions, sampling options, and streaming responses.
- `requirements.txt` — Python dependencies (`groq` and `python-dotenv`).
- `.env.example` — Environment variable template for `GROQ_API_KEY`.
- `.gitignore` — Excludes local secrets (`.env`), virtual environments, and Python/Jupyter caches.
- `Untitled0.ipynb` — Original Google Colab starter notebook.

## Setup

1. Create and activate a virtual environment (optional, recommended):

   ```bash
   python -m venv .venv
   # Windows PowerShell
   .venv\Scripts\Activate.ps1
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Configure your Groq API key:

   ```bash
   copy .env.example .env
   ```

   Edit `.env` and set `GROQ_API_KEY` to your key from the [Groq Console](https://console.groq.com/keys).

## Usage

Run with the default prompt (`"Explain quantum computing in one sentence."`) and model (`openai/gpt-oss-20b`):

```bash
python main.py
```

Pass a custom prompt, model, system prompt, or enable streaming:

```bash
python main.py "What makes LPU inference fast?"
python main.py --prompt "Summarize REST vs GraphQL" --model llama-3.3-70b-versatile --stream
python main.py -s "Answer concisely in bullet points." -p "Explain HTTP caching"
```

View all available options:

```bash
python main.py --help
```
