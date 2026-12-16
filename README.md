# Sartiq Catalogue Studio

**Team btc** at Neural Wave 2026 (USI Lugano, 16–18 October 2026), [Sartiq](https://sartiq.com) challenge.

Sartiq Catalogue Studio turns 1–5 amateur smartphone photos of one garment into a clean
studio flat-lay packshot: a 1200 × 1800 PNG on a white background, ready for a product page.
It runs from the command line for batch submissions and behind a web app that shows live
progress and every intermediate image.

| Best dev leaderboard score | Time per garment | Hosted model calls | Photos per garment |
|:---:|:---:|:---:|:---:|
| **69.08** (from 49.65 in under six hours) | **≈ 80 s**, fully automatic | **6** (3 cached, 8 max) | **1–5**: flat, on a hanger or on a mannequin |

The idea: don't ask one generative model to do everything. The pipeline first works out which
object is the product, where it is and which pixels belong to it. Then it gives the generator a
clean, honest reference and lets it do the one thing only it can do: re-pose, flatten, press and
relight the garment. Finally it checks and corrects the result against the original photos. The
generator decides the shape; the photos stay the source of truth for colour.

The full write-up, with the capture protocol and results, is in
[`dev/doc/writeup/writeup.pdf`](dev/doc/writeup/writeup.pdf).

---

## Tech stack

| Layer | Technology |
|---|---|
| Orchestration | [LangGraph](https://github.com/langchain-ai/langgraph) state graph with a conditional repair branch (`backend/pipeline.py`) |
| Hosted models | [fal.ai](https://fal.ai) through `fal-client`: Moondream 3 (query + detect), SAM 3, Nano Banana 2.1 Edit, BiRefNet v2 |
| Image processing | Pillow (EXIF orientation, ICC → sRGB, compositing), OpenCV and NumPy (white balance, colour correction, fragment cleanup) |
| Backend API | FastAPI + Uvicorn, background jobs on a thread pool, progress streamed with Server-Sent Events |
| Frontend | React 18 + TypeScript, built with Vite 5; three.js for the generation animation, lucide-react icons |
| Scoring | The organisers' frozen scorer (`scorer/`): PyTorch (CPU), rembg `u2net`, LPIPS, OpenCLIP ViT-B-32, SSIM |
| Tooling | Python 3.12 + [uv](https://docs.astral.sh/uv/) for the scorer, pytest, npm |

Every model call goes to fal.ai, so each run spends fal credits. Nothing runs on a local GPU.

---

## How it works

```
classify → locate → isolate → balance → restyle → inspect ─┬─────────────────────────────→ finish → verify
                                                           └→ repair_product → inspect_repair ┘
```

| Step | What it does | Model or library |
|---|---|---|
| `classify` | Names the main product and writes a short visual description. Extra views are tiled onto one local board, so this stays a single call | `fal-ai/moondream3-preview/query` |
| `locate` | Finds the physical product's bounding box, so a print on a T-shirt or clothes in the background are never taken for the product | `fal-ai/moondream3-preview/detect` |
| `isolate` | Segments the product; the mask is trusted only when it agrees with the detector | `fal-ai/sam-3/image` + OpenCV |
| `balance` | Crops the original photo around the product with an 8% margin (no hard cut-out), white-balances it and deduplicates the views | Pillow, OpenCV (`color.py`) |
| `restyle` | Generates one frontal, pressed flat lay, keeping colours, prints, lettering, straps and buttons | `google/nano-banana-2.1/edit` at 2K |
| `inspect` | Checks that exactly one product is visible | `fal-ai/moondream3-preview/query` |
| `repair_product` → `inspect_repair` | Only when a duplicate is found: one corrective edit plus a mandatory recheck | Nano Banana 2.1 Edit, Moondream 3 |
| `finish` | Mattes the product, removes stray detached fragments and pads it onto a 1200 × 1800 white canvas, keeping pale details and the soft shadow | `fal-ai/birefnet/v2` + Pillow |
| `verify` | Bounded colour correction towards the source photos, then colour-drift and background checks | OpenCV / NumPy (`quality.py`, `studio_fidelity.py`) |

Every step has a fallback, so a garment never fails silently. An unusable classification,
detection or mask falls back to the original photos; a missing matte keeps the generated image;
an inconclusive check marks the result `review_required` for a visual check. Classification,
detection and segmentation results are cached in memory for one hour, so rerunning the same
photo needs only 3 model calls.

The prompts are plain text files in
[`dev/btc-sartiq/backend/prompts/`](dev/btc-sartiq/backend/prompts/) and are re-read for every job,
so editing them needs no restart. `generation.txt` must contain `{{LIGHTING_INSTRUCTIONS}}` and
`{{GARMENT_DESCRIPTION}}` exactly once each.

Step-by-step details are in [`dev/doc/pipeline.md`](dev/doc/pipeline.md).

---

## Repository layout

```
.
├── dev/                        # our solution
│   ├── btc-sartiq/
│   │   ├── backend/            # LangGraph pipeline, FastAPI server, prompts
│   │   ├── frontend/           # React + Vite web app
│   │   ├── scripts/            # validate_studio.py (CLI), benchmark_studio.py
│   │   ├── tests/              # backend tests, with simulated fal responses
│   │   └── reference/          # code reused from the original project (attribution applies)
│   ├── compare_pipelines.py    # our pipeline vs. the hosted baseline, scored on the same inputs
│   ├── eval_val.py             # wrapper around the official evaluator
│   ├── baseline_nanobanana.py  # runs the organisers' hosted baseline with our .env
│   └── doc/                    # pipeline notes, how-to guides, LaTeX write-up
├── scorer/                     # official scorer (frozen, provided by Sartiq)
├── baselines/                  # organisers' baselines (identity, hosted model)
├── scripts/                    # organisers' holdout, evaluation and submission-check scripts
├── docs/                       # challenge statement, data, scoring and submission rules
└── tests/                      # tests for the organisers' scripts
```

Everything outside `dev/` comes from the Sartiq starter repository and is left unchanged.

---

## Getting started

### Prerequisites

* Python 3.10+ for the pipeline; Python 3.12 and [uv](https://docs.astral.sh/uv/) for the scorer
* Node.js and npm, only for the web app
* A [fal.ai](https://fal.ai) API key
* The challenge dataset (private, from the organisers), unpacked at `sartiq_neural_wave_2026/`
  in the repository root. The folder is gitignored and must never be committed.

### Install the pipeline

```bash
cd dev/btc-sartiq/backend
python -m venv .venv
.venv/bin/pip install -r requirements-dev.txt   # requirements.txt + pytest
cp -n .env.example .env                          # then set FAL_API_KEY
```

### Install the web app (optional)

```bash
cd dev/btc-sartiq/frontend
npm install
```

### Configuration

The backend reads `dev/btc-sartiq/backend/.env`. Restart the server after changing it.

| Variable | Default | Notes |
|---|---|---|
| `FAL_API_KEY` (or `FAL_KEY`) | — | Required |
| `FAL_IMAGE_MODEL` | `google/nano-banana-2.1/edit` | Pinned: any other value is rejected |
| `FAL_IMAGE_RESOLUTION` | `2K` | `1K`, `2K` or `4K` |
| `FAL_ANALYSIS_TIMEOUT` | `90` | Seconds, 15–300 |
| `FAL_ANALYSIS_MAX_SIDE` | `1280` | Pixels, 768–2048 |

Keep keys in `.env` or in environment variables only: never in the repo, in a submission or in
your git history.

---

## Usage

### Command line

From `dev/btc-sartiq/`:

```bash
# one photo
backend/.venv/bin/python scripts/validate_studio.py path/to/photo.jpg

# several photos of the SAME garment: the first is the main view, max 5
backend/.venv/bin/python scripts/validate_studio.py --views front.jpg back.jpg print.jpg
```

Without `--views`, each photo is treated as a separate product. Results go to
`validation/<folder>_<name>_studio.png`, next to the prompt, quality report, timings,
execution trace and classification (`.txt` / `.json`).

### Web app

Two terminals:

```bash
# 1. backend, on :8000
cd dev/btc-sartiq/backend
.venv/bin/uvicorn server:app --reload --port 8000

# 2. frontend, on :5173 (proxies /api to :8000)
cd dev/btc-sartiq/frontend
npm run dev
```

Open http://127.0.0.1:5173, upload or take the photos and press **Generate photo**. **View all
steps** opens every intermediate image.

The dev server also listens on the local network and prints a URL for your phone. On plain HTTP
the phone can still take a photo through the file picker; the live camera preview needs HTTPS
(for example through a Cloudflare quick tunnel, `*.trycloudflare.com` is already allowed).

### HTTP API

| Endpoint | Purpose |
|---|---|
| `POST /api/studio` | Multipart `file` (main photo) plus up to 4 `additional_files`. JPG, PNG or WebP, max 12 MB each and 48 MB in total. Returns `job_id` |
| `GET /api/jobs/{job_id}` | Status, result URL, quality report, prompts, metrics and execution trace |
| `GET /api/jobs/{job_id}/events` | The same data as a Server-Sent Events stream (used by the frontend) |
| `GET /api/jobs/{job_id}/images/{image_id}` | An intermediate preview image |
| `GET /api/config` | Models, limits, expected number of calls and output size |

A job ends as `complete`, `review_required` (an output exists but needs a visual check) or
`error`. Jobs live in memory and are lost when the backend restarts.

---

## Generating the submission

The challenge expects one image per garment at `submissions/<team>/<garment_id>/front.png`; our
team name is `btc`. [`dev/doc/how-to-submit.md`](dev/doc/how-to-submit.md) has the full
procedure. In short:

1. Set up the root scorer environment and the backend environment.
2. Run the pipeline on all 15 test garments `g01`–`g15` in parallel, with every photo of a garment
   passed through `--views` (about 105 fal calls in total). Garments that already have a
   `front.png` are skipped, so a rerun retries only the failures.
3. Validate and zip:

   ```bash
   .venv/bin/python scripts/make_submission.py --submissions submissions --team btc --dataset sartiq_neural_wave_2026 --zip
   ```

   It must report 0 errors and `test 15/15`.

---

## Scoring locally

The `dev` and `test` splits ship without targets, so local scores come from the example pairs in
`train/`. The final score is

```
0.40 colour + 0.25 LPIPS + 0.15 CLIP + 0.15 silhouette IoU + 0.05 SSIM   (0–100)
```

computed by the frozen official scorer after both images are segmented and aligned on the same
canvas ([`docs/SCORING.md`](docs/SCORING.md)).

* `dev/compare_pipelines.py` runs our pipeline and the organisers' hosted baseline on the same
  products and scores both.
* `dev/eval_val.py` scores existing predictions without generating anything.

Targets are only ever read by the official scorer; they are never sent to a generation model.
Environment setup and full commands are in [`dev/doc/how-to-score.md`](dev/doc/how-to-score.md).

---

## Tests

The backend tests use simulated fal responses, so they need no API key and cost nothing.

```bash
# backend, from dev/btc-sartiq/
backend/.venv/bin/python -m pytest -q tests

# frontend, from dev/btc-sartiq/frontend/
npm run typecheck
npm run build
npm run test:ui                           # UI smoke test
node --test scripts/progress.test.mjs     # needs a Node release with TypeScript type stripping

# organisers' scripts and scorer, from the repository root, with the uv environment
.venv/bin/python -m pytest tests scorer/tests -q
```

---

## Capture protocol

The pipeline accepts photos taken by anyone with a phone, but a few habits make the result
noticeably more faithful:

* **One to five photos per garment.** The first is the front view, the one the packshot
  reproduces. Extra photos of the back, of prints and of labels help keep those details right.
* **The whole garment, with a margin.** Nothing should cover or cut it. Other clothes in the
  frame are handled, but a clean frame is more reliable.
* **Any support works.** Flat on a surface, on a hanger or on a mannequin: the pipeline removes
  the support and flattens the garment. A smooth flat lay gives the most faithful silhouette.
* **Neutral, diffuse light.** Colour is taken from the photo, so avoid coloured or mixed light
  (a warm lamp, an orange wall, a window plus a bulb). A sheet of white paper in the frame is a
  cheap colour reference.
* **Get close enough for the details.** Prints and lettering survive only if they are sharp in at
  least one photo.

---

## Known limitations

* Generative editing can still alter lettering, prints and texture, or miss a duplicate. The
  automatic checks cover colour, background and product count only, so inspect results by eye.
* White balance is a heuristic: mixed or strongly coloured light marks the result
  `review_required`.
* The web backend has no authentication or quota, and jobs are not persisted.

---

## Team

Luca Abate, Gabriele Algisi, Diego Belloni, Patrick Lapo Pernisi, Luca Sciarini.

## Licence

The challenge material (`docs/`, `scorer/`, `baselines/`, `scripts/`, `tests/`) and the dataset
are provided by Sartiq under the Neural Wave hackathon terms of service. The dataset is for
internal hackathon use only and must not be redistributed. Code in
`dev/btc-sartiq/reference/` comes from the original project and keeps its attribution
obligations.
