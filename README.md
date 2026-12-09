# Review Mood API (practice, with AI)

Practice project for the Byte City (RUET CSE Fest 2K27) API preliminary. It implements the mock problem in
[SPEC.md](SPEC.md): read a customer review, say whether it is positive, negative, mixed (praise and a complaint) or neutral, and list what it is about.

**New to coding? Read [GUIDE.md](GUIDE.md) first.** It explains everything in plain words.

## How the AI is used

For every review the API:

1. **Checks the input** (your code, no AI).
2. **Asks an AI model** to classify the review (only if `AI_API_KEY` is set).
3. **Checks the AI's answer** (right words? number in range? known topics only?). Bad answers are thrown away.
4. **Uses built-in word rules instead** if the AI is missing, slow, down or wrong.

The reply says which one answered: `"source": "ai"` or `"source": "fallback"`.

## Run on Windows

First setup (needs Python 3.13):

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

Start the server (works without an AI key, using the built-in rules):

```powershell
.\.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

- Test page (click "Try it out"): http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

### Turn the AI on

Get a free key from Groq (console.groq.com) or Google AI Studio (aistudio.google.com). Then, in the same PowerShell window:

```powershell
$env:AI_API_KEY = "paste-your-key-here"
```

| Setting | Meaning | Default |
|---|---|---|
| `AI_API_KEY` | Your secret key. If missing, the AI is never called. | none |
| `AI_BASE_URL` | Address of an OpenAI-style AI service | `https://api.groq.com/openai/v1` |
| `AI_MODEL` | Model name (check the provider's list; names change) | `llama-3.3-70b-versatile` |
| `AI_TIMEOUT` | Seconds to wait for the AI before giving up | `2.0` |
| `AI_REASONING_EFFORT` | Optional. `minimal` makes Gemini skip most of its slow "thinking" | not sent |

The live demo uses Google Gemini: `AI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai`,
`AI_MODEL=gemini-3.5-flash-lite`, `AI_REASONING_EFFORT=minimal`, `AI_TIMEOUT=1.8`.
Lessons from setting it up: `gemini-2.5-flash` is refused for new accounts (HTTP 404), and the free model is
sometimes slow or overloaded (HTTP 503), so some answers come from the fallback. The server logs say why each time.
**Never write the key in a file that goes to GitHub.** On Render/Railway, put it in the "Environment variables" screen.

## Check it

```powershell
.\.venv\Scripts\python -m pytest -q
```

144 automatic checks: every endpoint, every error, every way the AI can fail (wrong format, timeout, error codes, nonsense),
parallel requests, and that the secret key never leaks.

With the server running in another window:

```powershell
.\.venv\Scripts\python judge_check.py http://127.0.0.1:8000
```

`judge_check.py` acts like the contest grader over real HTTP (31 public and hidden style cases, with timings).

To practise with a pretend AI (no key needed), run `fake_ai_server.py` in one window, then start the API with
`$env:AI_API_KEY="fake"; $env:AI_BASE_URL="http://127.0.0.1:9100/v1"`. Put the words `SLOWAI`, `BADAI` or `ERRORAI`
in a review to watch the API survive a slow, confused or broken AI.

## Files

| File | Job |
|---|---|
| `SPEC.md` | The problem statement (written to mimic the organisers) |
| `app/validation.py` | Input rules. Runs before the AI sees anything. |
| `app/schemas.py` | The exact shapes of every answer and error, shown on the /docs page |
| `app/analyzer.py` | Asks the AI, checks its answer, and holds the fallback word rules |
| `app/main.py` | The addresses (endpoints) and the single error format |
| `tests/test_api.py` | Automated tests |
| `judge_check.py` | Grader-style HTTP checks |
| `fake_ai_server.py` | Pretend AI service for practice |
| `GUIDE.md` | Plain-words explanation for beginners |

## Tech stack and credits

- Python 3.13, [FastAPI](https://fastapi.tiangolo.com/) (MIT), [Uvicorn](https://www.uvicorn.org/) (BSD-3),
  [HTTPX](https://www.python-httpx.org/) (BSD-3), [pytest](https://pytest.org/) (MIT)
- AI model: any OpenAI-compatible chat service (default: a Llama model on Groq). The fallback uses no model, only word lists.
- Reviews are fictional.

## AI tools used

- **Claude Code** (Anthropic, Claude Sonnet 5.5) wrote the spec, code, tests and docs as a rehearsal, with the team reviewing.
