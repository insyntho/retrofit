# human battery

520 curves for people to label by hand, plus a tap-to-label web app.

**Download everything:** [`human-battery.zip`](human-battery.zip) (~11 MB, all PNGs + JSONs + the app).

## What's in here

* 24 folders, one per rune object `Rune(y, x, m, osc)`, 20 curves each:
  `y` in {plain, log, logit} x `x` in {plain, log} x `m` in {1, 2} x `osc` in {no, yes}.
  Folder name = `<y>-<x>-m<m>[-osc]`, e.g. `logit-log-m2-osc/`.
* `mixed/`: 40 compositions (pieces in sequence like rise-hold-fall, or two runes added).
* Every curve = `<id>.png` + `<id>.json`. The PNG is the "draw your boxes" look: string (black)
  through the pins (grey), the straight lines between pins (dreptele, orange), 0.05 time grid.
  No heat, no boxes, no family name. The title is a blind number `#001`-`#520`.
* The JSON holds the truth: object, formula, drawn params, pin `t` / `y` (exact, no noise).
* `index.json`: blind number -> curve id -> object.

How a rune becomes a curve is written at the top of `eval/human_battery.py` (one reading of the
grammar: x = time warp, y = link the curve is straight in, m = number of components, osc = a
wave whose envelope lives in the same link). Mushy curves get redrawn (too straight, aliased
waves, invisible waves, string straying from the truth). Regenerate with
`python -m eval.human_battery` (seeded, so it reproduces the same 520).

## Labelling app (`app/`)

Open `app/index.html` (or the one-file `app/labeller_standalone.html`) in a browser.

* Tap the plot to drop a vertical ruler; tap a ruler to remove it.
* Segments alternate **blue = interesting (the heading turns)** / **red = flat (straight, any slope)**.
  The "starts BLUE / RED" button (or `S`) picks the first colour.
* `Z` undo, `N` / `Enter` / `→` save + next, `←` prev, `K` skip.
* Put your name in, pick a slot 1-5. Everyone gets the same 10 calibration curves (#001-#010,
  for an agreement check), then slot-specific ones (~100 each, aim for 50).
* "∞ random" mode makes fresh curves in the browser from the same grammar (truth + pins are
  saved with the label).
* Labels autosave in the browser. **Export labels JSON** when done and send the file over.

Merge everyone's files:

```
python human-battery/merge_labels.py labels_*.json > all_labels.json
```

Rulers are in normalized time (same x axis as the PNGs). Join to truth on `curve_id`.
