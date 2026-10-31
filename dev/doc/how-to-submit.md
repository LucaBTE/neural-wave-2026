
## Root venv setup

```bash
uv venv --python 3.12
uv pip install --python .venv torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv -e 'scorer[test]'
```


## Backend venv setup

```bash
cd dev/btc-sartiq/backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Remember to add fal key to `.env`


## Layout

```
submissions/btc/<garment_id>/front.png
```

- Only the test garments are submitted: `g01`–`g15`
- A missing test garment scores 0, so submit all 15


## Submitting

Run from `neural-wave-2026/` after setup

1. Run the pipeline on every test garment

```bash
mkdir -p logs && .venv/bin/python -c "import json;[print(r['garment_id'],*['sartiq_neural_wave_2026/'+p for p in r['inputs']]) for r in map(json.loads, open('sartiq_neural_wave_2026/test/inputs.jsonl'))]" | xargs -P 15 -L 1 bash -c '
  id=$0; first=$1
  [ -f submissions/btc/$id/front.png ] && { echo "SKIP $id"; exit 0; }
  dev/btc-sartiq/backend/.venv/bin/python dev/btc-sartiq/scripts/validate_studio.py --views "$@" > logs/$id.log 2>&1 || {
    echo "FAIL $id"; exit 0; }
  mkdir -p submissions/btc/$id
  cp dev/btc-sartiq/validation/${id}_$(basename ${first%.*})_studio.png submissions/btc/$id/front.png
  echo "OK $id"'
```

`--views` sends all the garment's photos as views of one garment (first is primary, max 5)

Runs all 15 garments at once, each logging to `logs/<garment_id>.log`. Garments that already have a `front.png` are skipped, so a rerun retries only the failures

Up to 7 fal calls per garment, about 105 for all 15

2. Validate and zip:

```bash
.venv/bin/python scripts/make_submission.py --submissions submissions --team btc --dataset sartiq_neural_wave_2026 --zip
```

Must report 0 errors and `coverage btc: ... test 15/15`. The 27 dev garments show up as "not submitted" warnings, which is expected. Writes `btc.zip` with everything under `submissions/btc/`, so first remove any `d*` folders left from earlier runs

3. Hand in, through the channel the organisers announce:
    1. `btc.zip`
    2. the pipeline source, with dependencies and run instructions
    3. the capture-protocol write-up
