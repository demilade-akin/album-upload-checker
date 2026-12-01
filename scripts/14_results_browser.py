"""
Offline results browser for the test albums, for the live demo.

  python scripts/14_results_browser.py

Writes results/browser/index.html: one self-contained page (HTML, CSS and JavaScript, no external libraries) that
opens by double-clicking. It shows the headline numbers, a clickable confusion matrix, filters, sorting and a card
for every test image with the type classifier's output, the album verifier's score and the hand-check verdicts.

Inputs (read only)
  results/part_classifier/predictions.csv, results/part_classifier/metrics.json
  results/verifier/checks_test.csv (genuine checks, trained model), results/verifier/metrics.json
  results/audit/flags.csv, results/audit/hand_check.csv
  data/metadata/albums_all.csv, data/metadata/releases.csv (through the helpers in 11_audit.py)
  data/images/ (for the thumbnails and the full-size links)

Output (results/browser/, ignored by git because it depends on data/images/)
  index.html    the page, with the data embedded as JSON
  thumbs/       JPEG thumbnails, about 240 px on the long side. Existing thumbnails are skipped, so reruns are fast.

The script checks that the confusion matrix, accuracy and macro F1 it recomputes from predictions.csv match
part_classifier/metrics.json, and stops if they do not. Visible text uses the report's terms ("type", "disc").
The embedded data keeps the code's values ("part", "medium").
"""
import importlib.util, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RES = ROOT / "results"
OUT = RES / "browser"
THUMBS = OUT / "thumbs"
THUMB_SIZE = 240
PARTS = ["front", "back", "medium", "booklet"]

# Reuse the audit helpers (read_csv, album_info, release_details, term). The file name starts with a digit,
# so it cannot be imported by name. Importing it is safe: its argparse only runs in main().
_spec = importlib.util.spec_from_file_location("audit", ROOT / "scripts" / "11_audit.py")
audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit)
read_csv = audit.read_csv


def fail(msg):
    sys.exit(f"CHECK FAILED: {msg}")


def check_against_metrics(preds, pm):
    """Recompute the confusion matrix, accuracy and macro F1 and compare them with metrics.json."""
    idx = {p: k for k, p in enumerate(PARTS)}
    cm = [[0] * 4 for _ in PARTS]
    for p in preds:
        cm[idx[p["true_part"]]][idx[p["pred_part"]]] += 1
    if pm["confusion_matrix"]["labels"] != PARTS:
        fail(f"label order in metrics.json is {pm['confusion_matrix']['labels']}")
    if cm != pm["confusion_matrix"]["rows_true_cols_pred"]:
        fail(f"confusion matrix {cm} differs from metrics.json")
    n = sum(map(sum, cm))
    acc = sum(cm[k][k] for k in range(4)) / n
    f1s = []
    for k in range(4):
        tp, col, row = cm[k][k], sum(cm[j][k] for j in range(4)), sum(cm[k])
        prec, rec = tp / col, tp / row
        f1s.append(2 * prec * rec / (prec + rec))
    macro = sum(f1s) / 4
    if abs(acc - pm["accuracy"]) > 1e-9 or abs(macro - pm["macro_f1"]) > 1e-9:
        fail(f"accuracy {acc} / macro F1 {macro} differ from metrics.json")
    if n != pm["test_size"]["images"] or len({p["file"] for p in preds}) != n:
        fail(f"{n} predictions, {len({p['file'] for p in preds})} unique files, "
             f"metrics.json says {pm['test_size']['images']}")
    if len({p["album"] for p in preds}) != pm["test_size"]["albums"]:
        fail("album count differs from metrics.json")
    return cm


def thumb_path(file):
    return THUMBS / Path(file).relative_to("images")


def make_thumb(file):
    dst = thumb_path(file)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(DATA / file) as im:
        im.draft("RGB", (THUMB_SIZE * 2, THUMB_SIZE * 2))   # fast JPEG decode at reduced size
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((THUMB_SIZE, THUMB_SIZE), Image.LANCZOS)
        im.save(dst, "JPEG", quality=82, optimize=True)


def make_thumbs(files):
    todo = [f for f in files if not thumb_path(f).exists()]
    if todo:
        with ProcessPoolExecutor() as ex:
            list(ex.map(make_thumb, todo, chunksize=16))
    print(f"Thumbnails: {len(todo)} made, {len(files) - len(todo)} already there")


def build_rows(preds, match_of, score_of, flags, hand):
    names, rg_ids = audit.album_info()
    details = audit.release_details()
    folders = sorted({p["album"] for p in preds}, key=lambda a: names.get(a, a).lower())
    a_idx = {a: k for k, a in enumerate(folders)}
    flags_of, hand_of = {}, {}
    for f in flags:
        flags_of.setdefault(f["file"], []).append([f["flag_type"], int(f["rank"])])
    for h in hand:
        hand_of.setdefault(h["file"], []).append([h["flag_type"], int(h["rank"]), h["verdict"].strip(),
                                                  h["note"].strip()])
    rows = []
    for p in preds:
        f = p["file"]
        rows.append({
            "f": str(Path(f).relative_to("images")),
            "a": a_idx[p["album"]],
            "r": p["release_id"],
            "d": details.get(p["release_id"], ""),
            "t": PARTS.index(p["true_part"]),
            "p": PARTS.index(p["pred_part"]),
            "pr": [float(p[f"p_{k}"]) for k in PARTS],
            "s": score_of.get(f),
            "m": match_of.get(f),
            "fl": flags_of.get(f, []),
            "hc": hand_of.get(f, []),
        })
    albums = [[names.get(a, a), rg_ids.get(a, "")] for a in folders]
    return rows, albums


def main():
    preds = read_csv(RES / "part_classifier" / "predictions.csv")
    pm = json.load(open(RES / "part_classifier" / "metrics.json"))
    vm = json.load(open(RES / "verifier" / "metrics.json"))
    thr = vm["settings"]["trained"]["threshold"]
    genuine = [c for c in read_csv(RES / "verifier" / "checks_test.csv") if c["check_type"] == "genuine"]
    score_of = {c["query_file"]: float(c["score_trained"]) for c in genuine}
    match_of = {c["query_file"]: int(c["match_trained"]) for c in genuine}
    flags = read_csv(RES / "audit" / "flags.csv")
    hand = read_csv(RES / "audit" / "hand_check.csv")

    cm = check_against_metrics(preds, pm)
    files = {p["file"] for p in preds}
    for name, rs, key in (("flags.csv", flags, "file"), ("hand_check.csv", hand, "file"),
                          ("genuine checks", genuine, "query_file")):
        stray = [r[key] for r in rs if r[key] not in files]
        if stray:
            fail(f"{len(stray)} rows in {name} are not test predictions, e.g. {stray[0]}")
    if any((s >= thr) != bool(match_of[f]) for f, s in score_of.items()):
        fail("match_trained disagrees with score_trained >= threshold")

    OUT.mkdir(parents=True, exist_ok=True)
    make_thumbs(sorted(files))
    rows, albums = build_rows(preds, match_of, score_of, flags, hand)

    trained = vm["test"]["trained"]["all"]
    data = {
        "thr": thr, "cm": cm, "rows": rows, "albums": albums,
        "stats": {"accuracy": pm["accuracy"], "macro_f1": pm["macro_f1"], "auc": trained["auc"],
                  "images": pm["test_size"]["images"], "albums": pm["test_size"]["albums"],
                  "releases": pm["test_size"]["releases"]},
    }
    blob = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    page = PAGE.replace("/*__DATA__*/", blob)
    (OUT / "index.html").write_text(page, encoding="utf-8")

    n_hand = len({h["file"] for h in hand})
    print(f"Images: {len(rows)} in {len(albums)} albums. Genuine album checks: {len(genuine)} "
          f"(threshold {thr:.4f}). Flags: {len(flags)}. Hand-checked: {len(hand)} rows, {n_hand} images.")
    print(f"Page: {(OUT / 'index.html').relative_to(ROOT)} ({len(page.encode()) / 1e6:.2f} MB)")


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Upload checker: test albums</title>
<style>
:root{
  --teal:#23373B; --teal-2:#2F4A4F; --orange:#EB811B; --green:#14B03D; --red:#C0504D;
  --bg:#FAFAFA; --card:#FFFFFF; --text:#1E2B2E; --muted:#5F6B6D; --line:#E4E8E8; --thumb-bg:#EEF1F1;
  --green-bg:#E3F5E8; --red-bg:#F8E5E4; --orange-bg:#FDF1E5;
  --s1:8px; --s2:16px; --s3:24px; --s4:32px; --s5:40px; --s6:48px;
  --radius:8px; --shadow:0 1px 3px rgba(35,55,59,.10),0 1px 2px rgba(35,55,59,.06);
  --shadow-hover:0 4px 12px rgba(35,55,59,.14);
  --font:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
}
*{box-sizing:border-box}
html,body{margin:0;background:var(--bg);color:var(--text);font-family:var(--font);font-size:15px;line-height:1.4}
a{color:var(--teal)}
.wrap{max-width:1600px;margin:0 auto;padding:0 var(--s4)}

/* header: moloch frame title */
header{background:var(--teal);color:#fff;border-bottom:3px solid var(--orange)}
header .wrap{display:flex;flex-wrap:wrap;align-items:flex-end;justify-content:space-between;gap:var(--s3);
  padding-top:var(--s3);padding-bottom:var(--s3)}
header h1{margin:0;font-size:28px;font-weight:600;letter-spacing:.2px}
header .sub{margin-top:4px;font-size:15px;color:rgba(255,255,255,.75)}
.stats{display:flex;gap:var(--s4);flex-wrap:wrap}
.stat .v{font-size:36px;font-weight:300;line-height:1.1;font-variant-numeric:tabular-nums}
.stat .l{font-size:13px;color:rgba(255,255,255,.75);margin-top:2px}

/* panels */
.panels{display:grid;grid-template-columns:auto minmax(0,1fr);gap:var(--s3);margin:var(--s3) 0}
.panel{background:var(--card);border-radius:var(--radius);box-shadow:var(--shadow);padding:var(--s3)}
.panel h2{margin:0 0 var(--s2);font-size:13px;font-weight:600;letter-spacing:.6px;text-transform:uppercase;color:var(--muted)}

/* confusion matrix */
.cm{display:grid;grid-template-columns:auto repeat(4,84px);gap:4px;align-items:center}
.cm .ax{font-size:13px;color:var(--muted);text-align:center}
.cm .rl{font-size:14px;color:var(--text);text-align:right;padding-right:var(--s1)}
.cm .cl{font-size:14px;text-align:center;padding-bottom:2px}
.cm .corner{font-size:13px;color:var(--muted);text-align:right;padding-right:var(--s1);line-height:1.2}
.cell{height:64px;border-radius:6px;border:0;cursor:pointer;font-family:var(--font);display:flex;flex-direction:column;
  align-items:center;justify-content:center;transition:transform .08s,box-shadow .08s;outline:3px solid transparent;outline-offset:1px}
.cell .n{font-size:20px;font-weight:600;font-variant-numeric:tabular-nums}
.cell .pc{font-size:13px;opacity:.85}
.cell:hover{transform:translateY(-1px);box-shadow:var(--shadow-hover)}
.cell.sel{outline-color:var(--orange)}
.cell.diag .n::after{content:" ✓";font-size:14px;font-weight:400}
.cm-note{margin-top:var(--s2);font-size:13px;color:var(--muted);max-width:420px}

/* filters */
.filters{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:var(--s2)}
.fpanel{display:flex;flex-direction:column}
.legend{margin-top:auto;padding-top:var(--s3);display:flex;flex-wrap:wrap;gap:var(--s1) var(--s3);font-size:13px;color:var(--muted);align-items:center}
.legend .chip{margin-right:6px}
.field label,.field .lab{display:block;font-size:13px;color:var(--muted);margin-bottom:4px}
select{width:100%;font:inherit;font-size:15px;padding:7px 10px;border:1px solid var(--line);border-radius:6px;
  background:#fff;color:var(--text)}
select.active{border-color:var(--orange);box-shadow:0 0 0 1px var(--orange)}
.checks{display:flex;flex-wrap:wrap;gap:6px var(--s3);padding-top:6px}
.checks label{display:flex;align-items:center;gap:var(--s1);font-size:15px;color:var(--text);margin:0;cursor:pointer}
.checks input{accent-color:var(--orange);width:16px;height:16px}
.checks label.active{color:var(--orange);font-weight:600}
.fhead{display:flex;justify-content:space-between;align-items:baseline}
button{font:inherit}
.clear{border:1px solid var(--line);background:#fff;color:var(--teal);border-radius:6px;padding:6px 14px;font-size:14px;cursor:pointer}
.clear:hover{border-color:var(--orange);color:var(--orange)}

/* toolbar */
.toolbar{position:sticky;top:0;z-index:5;background:rgba(250,250,250,.96);backdrop-filter:blur(4px);
  border-bottom:1px solid var(--line);margin:0 calc(-1 * var(--s4));padding:var(--s1) var(--s4)}
.toolbar .in{display:flex;align-items:center;gap:var(--s2);flex-wrap:wrap;min-height:44px}
.count{font-size:16px}
.count b{font-variant-numeric:tabular-nums}
.chips{display:flex;gap:var(--s1);flex-wrap:wrap}
.fchip{background:var(--orange-bg);color:#9A4F07;border:1px solid #F3C89C;border-radius:999px;padding:3px 6px 3px 12px;font-size:13px;
  display:inline-flex;align-items:center;gap:4px}
.fchip button{border:0;background:none;color:#9A4F07;cursor:pointer;font-size:15px;line-height:1;padding:0 4px}
.toolbar .sortf{margin-left:auto;display:flex;align-items:center;gap:var(--s1)}
.toolbar .sortf label{font-size:13px;color:var(--muted);white-space:nowrap}
.toolbar .sortf select{width:auto}
.hint{font-size:13px;color:var(--muted);padding:0 0 var(--s1)}

/* cards */
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:var(--s3);padding:var(--s2) 0 var(--s3)}
.card{background:var(--card);border-radius:var(--radius);box-shadow:var(--shadow);overflow:hidden;cursor:pointer;
  display:flex;flex-direction:column;outline:3px solid transparent;transition:box-shadow .12s}
.card:hover{box-shadow:var(--shadow-hover)}
.card.pinned{outline-color:var(--orange)}
.card:focus-visible{outline-color:var(--teal)}
.thumb{position:relative;height:220px;background:var(--thumb-bg);display:flex;align-items:center;justify-content:center}
.thumb a{display:flex;width:100%;height:100%;align-items:center;justify-content:center;cursor:zoom-in}
.thumb img{max-width:100%;max-height:100%;object-fit:contain;display:block}
.probs{position:absolute;left:0;right:0;bottom:0;background:#fff;padding:10px 12px;box-shadow:0 -2px 8px rgba(35,55,59,.12);
  display:none;pointer-events:none}
.card:hover .probs,.card.pinned .probs{display:block}
.pb{display:grid;grid-template-columns:62px 1fr 42px;align-items:center;gap:var(--s1);font-size:13px;height:20px}
.pb .bar{height:8px;background:var(--line);border-radius:4px;overflow:hidden}
.pb .bar i{display:block;height:100%;width:var(--w);background:var(--teal-2);border-radius:4px}
.pb.on{font-weight:700}
.pb.on .bar i{background:var(--orange)}
.pb b{font-weight:inherit;text-align:right;font-variant-numeric:tabular-nums}
.body{padding:var(--s2);display:flex;flex-direction:column;gap:10px;flex:1}
.album{font-weight:600;font-size:15px;line-height:1.3}
.det{font-size:13px;color:var(--muted);margin-top:2px}
.row{display:flex;align-items:center;justify-content:space-between;gap:var(--s1);font-size:14px}
.row .k{color:var(--muted);font-size:13px}
.chip{display:inline-block;border-radius:999px;padding:2px 10px;font-size:13px;font-weight:600;white-space:nowrap}
.ok{background:var(--green-bg);color:#0B7A2A}
.bad{background:var(--red-bg);color:#9E3330}
.na{background:var(--thumb-bg);color:var(--muted);font-weight:500}
.thr{color:var(--muted);font-size:13px}
.hc{border-left:3px solid var(--orange);background:var(--orange-bg);border-radius:0 6px 6px 0;padding:6px 10px;font-size:13px}
.hc .vd{font-weight:700;color:#8A4706}
.hc .nt{color:var(--text);margin-top:2px}
.flagl{font-size:13px;color:#8A4706}
.links{margin-top:auto;display:flex;gap:4px var(--s2);flex-wrap:wrap;font-size:13px;padding-top:2px}
.links a{text-decoration:none;color:var(--teal);font-weight:500}
.links a:hover{color:var(--orange);text-decoration:underline}
.more{display:block;margin:0 auto var(--s6);border:1px solid var(--teal);background:#fff;color:var(--teal);border-radius:6px;
  padding:10px 24px;font-size:15px;cursor:pointer}
.more:hover{background:var(--teal);color:#fff}
.empty{text-align:center;color:var(--muted);padding:var(--s6) 0;font-size:16px}
@media (max-width:980px){.panels{grid-template-columns:1fr}.toolbar .sortf{margin-left:0}}
</style></head>
<body>
<header><div class="wrap">
  <div><h1>Upload checker: test albums</h1>
  <div class="sub">Type classifier and album verifier on albums never seen in training</div></div>
  <div class="stats" id="stats"></div>
</div></header>

<main class="wrap">
  <section class="panels">
    <div class="panel">
      <h2>Confusion matrix</h2>
      <div class="cm" id="cm"></div>
      <div class="cm-note">Click a cell to show those images. Shading shows the share of each uploader tag.
        “Disc” is the CD or vinyl itself.</div>
    </div>
    <div class="panel fpanel">
      <div class="fhead"><h2>Filters</h2><button class="clear" id="clear">Clear filters</button></div>
      <div class="filters">
        <div class="field"><label for="f-check">Type check</label>
          <select id="f-check"><option value="">All</option><option value="ok">Correct</option><option value="bad">Wrong</option></select></div>
        <div class="field"><label for="f-true">Uploader tag</label><select id="f-true"></select></div>
        <div class="field"><label for="f-pred">Predicted type</label><select id="f-pred"></select></div>
        <div class="field"><label for="f-acheck">Album check</label>
          <select id="f-acheck"><option value="">All</option><option value="pass">Passed</option><option value="fail">Failed</option></select></div>
        <div class="field"><label for="f-album">Album</label><select id="f-album"></select></div>
        <div class="field"><label for="f-verdict">Hand-check verdict</label>
          <select id="f-verdict"><option value="">Any</option><option>real mislabel</option><option>model error</option><option>unclear</option></select></div>
        <div class="field" style="grid-column:1/-1"><span class="lab">Show only</span><div class="checks">
          <label id="l-flagged"><input type="checkbox" id="f-flagged"> Flagged by the audit</label>
          <label id="l-hand"><input type="checkbox" id="f-hand"> Hand-checked</label></div></div>
      </div>
      <div class="legend" id="legend"></div>
    </div>
  </section>

  <div class="hint">Hover over or click a card to see all four type probabilities. Click an image to open it full size.</div>
  <div class="toolbar"><div class="in">
    <div class="count" id="count"></div>
    <div class="chips" id="chips"></div>
    <div class="sortf"><label for="sort">Sort by</label>
      <select id="sort">
        <option value="cdesc">Type confidence, high to low</option>
        <option value="casc">Type confidence, low to high</option>
        <option value="sasc">Album score, low to high</option>
        <option value="name">Album name</option>
      </select></div>
  </div></div>

  <section class="grid" id="grid"></section>
  <div class="empty" id="empty" hidden>No images match these filters.</div>
  <button class="more" id="more" hidden>Show more</button>
</main>

<script type="application/json" id="data">/*__DATA__*/</script>
<script>
"use strict";
const D = JSON.parse(document.getElementById("data").textContent);
const TYPES = ["front", "back", "disc", "booklet"];
const PAGE = 120, THR = D.thr, ROWS = D.rows, ALBUMS = D.albums;
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const fmtInt = n => n.toLocaleString("en-US");
const pct = (x, d = 0) => (x * 100).toFixed(d) + "%";
const share = x => x > 0 && x < 0.005 ? "<1%" : pct(x);

// header
const S = D.stats;
$("stats").innerHTML = [
  [pct(S.accuracy, 1), "type accuracy"], [S.macro_f1.toFixed(3), "type macro F1"],
  [S.auc.toFixed(3), "album check AUC"], [fmtInt(S.images), "test images"], [fmtInt(S.albums), "test albums"],
].map(([v, l]) => `<div class="stat"><div class="v">${v}</div><div class="l">${l}</div></div>`).join("");

$("legend").innerHTML =
  `<span><span class="chip ok">98%</span>tag and predicted type agree</span>` +
  `<span><span class="chip bad">98%</span>they disagree</span>` +
  `<span><span class="chip ok">pass</span><span class="chip bad">fail</span>album score vs threshold ${THR.toFixed(3)}, set on validation albums</span>`;

// selects
const typeOpts = '<option value="">All</option>' + TYPES.map((t, k) => `<option value="${k}">${t}</option>`).join("");
$("f-true").innerHTML = typeOpts; $("f-pred").innerHTML = typeOpts;
$("f-album").innerHTML = '<option value="">All albums</option>' +
  ALBUMS.map((a, k) => `<option value="${k}">${esc(a[0])}</option>`).join("");

// confusion matrix
const cm = D.cm;
function drawCM() {
  let h = `<div class="corner">uploader tag ↓<br>predicted →</div>` + TYPES.map(t => `<div class="cl">${t}</div>`).join("");
  cm.forEach((row, t) => {
    const tot = row.reduce((a, b) => a + b, 0);
    h += `<div class="rl">${TYPES[t]}</div>`;
    row.forEach((n, p) => {
      const f = n / tot, a = 0.06 + 0.94 * f;
      const fg = f > 0.45 ? "#fff" : "var(--text)";
      h += `<button class="cell${t === p ? " diag" : ""}" data-t="${t}" data-p="${p}" title="${fmtInt(n)} images tagged ${TYPES[t]}, predicted ${TYPES[p]}"
        style="background:rgba(35,55,59,${a.toFixed(3)});color:${fg}"><span class="n">${fmtInt(n)}</span><span class="pc">${share(f)}</span></button>`;
    });
  });
  $("cm").innerHTML = h;
}
drawCM();
$("cm").addEventListener("click", e => {
  const c = e.target.closest(".cell"); if (!c) return;
  const t = c.dataset.t, p = c.dataset.p;
  if ($("f-true").value === t && $("f-pred").value === p) { $("f-true").value = ""; $("f-pred").value = ""; }
  else { $("f-true").value = t; $("f-pred").value = p; $("f-check").value = ""; }
  apply();
});

// album name order (ALBUMS is already sorted by name in Python)
function state() {
  return {
    check: $("f-check").value, t: $("f-true").value, p: $("f-pred").value, ac: $("f-acheck").value,
    album: $("f-album").value, verdict: $("f-verdict").value, flagged: $("f-flagged").checked,
    hand: $("f-hand").checked, sort: $("sort").value,
  };
}
function matches(r, s) {
  if (s.check === "ok" && r.t !== r.p) return false;
  if (s.check === "bad" && r.t === r.p) return false;
  if (s.t !== "" && r.t !== +s.t) return false;
  if (s.p !== "" && r.p !== +s.p) return false;
  if (s.ac === "pass" && r.m !== 1) return false;
  if (s.ac === "fail" && r.m !== 0) return false;
  if (s.album !== "" && r.a !== +s.album) return false;
  if (s.flagged && !r.fl.length) return false;
  if (s.hand && !r.hc.length) return false;
  if (s.verdict && !r.hc.some(h => h[2] === s.verdict)) return false;
  return true;
}
const conf = r => r.pr[r.p];
const sorters = {
  cdesc: (a, b) => conf(ROWS[b]) - conf(ROWS[a]),
  casc: (a, b) => conf(ROWS[a]) - conf(ROWS[b]),
  sasc: (a, b) => { const x = ROWS[a].s, y = ROWS[b].s;
    return (x === null) - (y === null) || (x ?? 0) - (y ?? 0); },
  name: (a, b) => ROWS[a].a - ROWS[b].a || ROWS[a].r.localeCompare(ROWS[b].r) || ROWS[a].t - ROWS[b].t,
};

function card(i) {
  const r = ROWS[i], ok = r.t === r.p, alb = ALBUMS[r.a];
  const probs = r.pr.map((x, k) => `<div class="pb${k === r.p ? " on" : ""}"><span>${TYPES[k]}</span>` +
    `<span class="bar"><i style="--w:${(x * 100).toFixed(1)}%"></i></span><b>${share(x)}</b></div>`).join("");
  const score = r.s === null
    ? `<span class="k">Album check</span><span class="chip na">no album check</span>`
    : `<span><span class="k">Album score</span> <b>${r.s.toFixed(3)}</b> <span class="thr">vs ${THR.toFixed(3)}</span></span>` +
      `<span class="chip ${r.m ? "ok" : "bad"}">${r.m ? "pass" : "fail"}</span>`;
  const flags = r.fl.length
    ? `<div class="flagl">${r.fl.map(([k, n]) => `${k === "part" ? "Type" : "Album"} flag #${n}`).join(" · ")}</div>` : "";
  const hc = r.hc.map(([k, n, v, note]) => `<div class="hc"><span class="thr">Hand-check:</span> <span class="vd">${esc(v || "no verdict")}</span>` +
    (r.hc.length > 1 ? ` <span class="thr">(${k === "part" ? "type" : "album"} flag)</span>` : "") +
    (note ? `<div class="nt">${esc(note)}</div>` : "") + `</div>`).join("");
  const full = "../../data/images/" + r.f;
  return `<article class="card" tabindex="0" data-i="${i}" data-rel="${r.r}">
  <div class="thumb"><a href="${esc(full)}" target="_blank" rel="noopener"><img src="thumbs/${esc(r.f)}" loading="lazy" alt=""></a>
    <div class="probs">${probs}</div></div>
  <div class="body">
    <div><div class="album">${esc(alb[0])}</div>${r.d ? `<div class="det">${esc(r.d)}</div>` : ""}</div>
    <div class="row"><span><span class="k">Tag</span> <b>${TYPES[r.t]}</b> <span class="k">→ predicted</span> <b>${TYPES[r.p]}</b></span>
      <span class="chip ${ok ? "ok" : "bad"}">${pct(conf(r))}</span></div>
    <div class="row">${score}</div>
    ${flags}${hc}
    <div class="links"><a href="https://musicbrainz.org/release/${r.r}/cover-art" target="_blank" rel="noopener">Release images ↗</a>
      <a href="https://musicbrainz.org/release-group/${alb[1]}" target="_blank" rel="noopener">Album on MusicBrainz ↗</a></div>
  </div></article>`;
}

let list = [], shown = 0;
function renderMore() {
  const end = Math.min(shown + PAGE, list.length);
  let h = "";
  for (let k = shown; k < end; k++) h += card(list[k]);
  $("grid").insertAdjacentHTML("beforeend", h);
  shown = end;
  updateCount();
}
function updateCount() {
  $("count").innerHTML = list.length === ROWS.length
    ? `Showing <b>${fmtInt(shown)}</b> of all <b>${fmtInt(ROWS.length)}</b> images`
    : `Showing <b>${fmtInt(shown)}</b> of <b>${fmtInt(list.length)}</b> matching images <span class="thr">(${fmtInt(ROWS.length)} total)</span>`;
  $("more").hidden = shown >= list.length;
  $("more").textContent = `Show more (${fmtInt(list.length - shown)} left)`;
  $("empty").hidden = list.length > 0;
}

const LABELS = {"f-check": "Type check", "f-true": "Tag", "f-pred": "Predicted", "f-acheck": "Album check",
  "f-album": "Album", "f-verdict": "Verdict"};
function drawChips(s) {
  const chips = [];
  for (const id of Object.keys(LABELS)) {
    const el = $(id); el.classList.toggle("active", el.value !== "");
    if (el.value !== "") chips.push([id, `${LABELS[id]}: ${el.options[el.selectedIndex].text}`]);
  }
  for (const id of ["f-flagged", "f-hand"]) {
    $(id).parentElement.classList.toggle("active", $(id).checked);
    if ($(id).checked) chips.push([id, id === "f-hand" ? "Hand-checked" : "Flagged"]);
  }
  $("chips").innerHTML = chips.map(([id, t]) =>
    `<span class="fchip">${esc(t)}<button data-id="${id}" aria-label="Remove filter">×</button></span>`).join("");
  document.querySelectorAll(".cell").forEach(c =>
    c.classList.toggle("sel", s.t === c.dataset.t && s.p === c.dataset.p));
}
$("chips").addEventListener("click", e => {
  const b = e.target.closest("button"); if (!b) return;
  const el = $(b.dataset.id);
  if (el.type === "checkbox") el.checked = false; else el.value = "";
  apply();
});

function apply() {
  const s = state();
  list = [];
  for (let i = 0; i < ROWS.length; i++) if (matches(ROWS[i], s)) list.push(i);
  list.sort(sorters[s.sort]);
  drawChips(s);
  $("grid").innerHTML = ""; shown = 0;
  renderMore();
}

["f-check", "f-true", "f-pred", "f-acheck", "f-album", "f-verdict", "f-flagged", "f-hand", "sort"]
  .forEach(id => $(id).addEventListener("change", apply));
$("clear").addEventListener("click", () => {
  ["f-check", "f-true", "f-pred", "f-acheck", "f-album", "f-verdict"].forEach(id => $(id).value = "");
  $("f-flagged").checked = false; $("f-hand").checked = false;
  apply();
});
$("more").addEventListener("click", renderMore);
new IntersectionObserver(es => { if (es[0].isIntersecting && shown < list.length) renderMore(); },
  {rootMargin: "600px"}).observe($("more"));

// pin probabilities: click on the card body or press Enter. Links and the image open normally.
$("grid").addEventListener("click", e => {
  if (e.target.closest("a")) return;
  const c = e.target.closest(".card"); if (c) c.classList.toggle("pinned");
});
$("grid").addEventListener("keydown", e => {
  if (e.key === "Enter" && e.target.classList.contains("card")) e.target.classList.toggle("pinned");
});

apply();
</script>
</body></html>
"""

if __name__ == "__main__":
    main()
