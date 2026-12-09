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

## Labelling app (`app/index.html`)

Live on GitHub Pages: https://insyntho.github.io/retrofit/ (password-gated; ask Edy). Landscape,
desktop + tablet. One self-contained HTML file, no data baked in.

* Every graph is **generated in the browser** from a seed, with the same rune grammar as
  `eval/human_battery.py` (uniform over the 24 runes, ~10% mixed). The first 10 graphs are the
  same seeds for everyone (calibration, to measure agreement); after that, fresh random seeds.
* On join: type your name. It goes into every file.
* Tap the plot to drop a vertical ruler; tap a ruler to remove it. Segments alternate
  **blue = interesting (the heading turns)** / **red = flat (straight, any slope)**.
  "starts BLUE / RED" picks the first colour. No rulers = one colour for the whole graph.
* **complete** downloads that graph's JSON (`hb_<name>_<curve id>.json`) and moves on. It holds:
  `truth` (object, params, y-mapping), `true_curve` (401 samples), `dots`, `string`, `marks`
  (start colour, rulers, segments), plus `seed` + `generator` to rebuild the curve.
* Keys: `Z` undo, `S` flip start colour, `Enter`/`N` complete, `K`/`→` skip, `←` back.
* The password is only a bot filter: it's a static page, so anyone who reads the source can get past it.

The PNG folders above are a fixed set for printing / eyeballing; the app doesn't use them.

Merge everyone's files:

```
python human-battery/merge_labels.py ~/Downloads/hb_*.json > all_labels.json
```

Rulers are in normalized time (same x axis as the plots).
