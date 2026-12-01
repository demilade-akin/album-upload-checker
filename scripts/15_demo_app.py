"""
Live upload demo for the presentation: a local web app on top of predict.py.

  python scripts/15_demo_app.py [--port 7860]

Then open http://127.0.0.1:7860. Runs offline once the dependencies are installed (Flask, TensorFlow, the cached
ResNet-50 ImageNet weights in ~/.keras/models) and the data is on disk (data/images/, data/features_resnet50.npz).

Drop or choose an image (or click a curated example), pick the claimed album from the 64 test albums, optionally
give the uploader's tag, and press Check. The page shows the four type probabilities, the album check (top-1 score
against the threshold, with the gallery image that gave the best match) and a one-line verdict.

All models, tables and the test albums' gallery embeddings load once at startup (predict.Checker). The gallery
rules are those of predict.py, so a dataset image never matches its own release. Uploads go to a temporary file
that is deleted after the check. Visible text uses the report's terms ("type", "disc"). The page follows
DESIGN.md and inlines assets/style.css, so it loads nothing from the internet.
"""
import argparse, importlib.util, json, os, sys, tempfile, time
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_from_directory
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import predict                                            # noqa: E402  (needs the path above)

DATA = ROOT / "data"
TYPES = {"front": "front", "back": "back", "medium": "disc", "booklet": "booklet"}   # data value -> report term

# Curated examples: (file, short title, why it is interesting)
EXAMPLES = [
    ("images/pink_floyd__the_dark_side_of_the_moon/back/b84ee12a-09ef-421b-82de-0441a926375b.jpg",
     "Dark Side", "back with the prism"),
    ("images/john_coltrane__a_love_supreme/back/77d06b99-117a-3ba3-8230-69361ad7be91.jpg",
     "A Love Supreme", "front in Back slot"),
    ("images/nas__illmatic/front/72ea76c1-0c5a-46cd-b394-b6e0f26aa647.jpg",
     "Illmatic", "clear front"),
    ("images/al_green__call_me/medium/bc050224-4ded-49c9-bdc9-96f82a374068.jpg",
     "Call Me", "plain disc"),
    ("images/pavement__wowee_zowee/booklet/808cc0a0-9575-32c7-a592-d2c8ce64e5c8.jpg",
     "Wowee Zowee", "booklet, front art"),
]

_spec = importlib.util.spec_from_file_location("audit", ROOT / "scripts" / "11_audit.py")
audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit)


def album_name(checker, folder):
    a = checker.albums[folder]
    return f"{a['artist']}: {a['album']}"


def verdict(pred, tag, match):
    """One line, e.g. "Looks like a front, but tagged as a back: type flag. Matches the album." """
    p = TYPES[pred]
    if tag and tag != pred:
        first = f"Looks like a {p}, but tagged as a {TYPES[tag]}: type flag"
    elif tag:
        first = f"Looks like a {p}, as tagged"
    else:
        first = f"Looks like a {p}"
    second = "Matches the album" if match else "Does not match the album: album flag"
    return f"{first}. {second}.", bool((tag and tag != pred) or not match)


def create_app():
    t0 = time.time()
    checker = predict.Checker()
    test_albums = sorted((f for f, s in checker.split.items() if s == "test"), key=lambda f: album_name(checker, f).lower())
    for f in test_albums:                                 # gallery embeddings once, not per request
        checker.album_embeddings(f)
    checker.features(DATA / EXAMPLES[0][0])               # warm up ResNet-50 so the first check is fast
    details = audit.release_details()
    manifest = {r["file"]: r for r in checker.rows}
    examples = []
    for k, (file, title, why) in enumerate(EXAMPLES):
        r = manifest[file]
        examples.append({"id": k, "file": file, "title": title, "why": why, "album": r["album"],
                         "tag": r["type"], "tag_label": TYPES[r["type"]]})
    albums = [{"folder": f, "name": album_name(checker, f)} for f in test_albums]
    style = (ROOT / "assets" / "style.css").read_text(encoding="utf-8")
    boot = json.dumps({"albums": albums, "examples": examples, "threshold": checker.threshold,
                       "types": TYPES}, ensure_ascii=False).replace("</", "<\\/")
    page = PAGE.replace("/*__STYLE__*/", style, 1).replace("/*__BOOT__*/", boot, 1) \
               .replace("__THR__", f"{checker.threshold:.3f}").replace("__NALB__", str(len(albums)))
    print(f"Loaded models, {len(checker.rows)} manifest rows and {len(test_albums)} test album galleries "
          f"in {time.time() - t0:.1f} s")

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 30 * 1024 * 1024

    @app.get("/")
    def index():
        return page

    @app.get("/image/<path:file>")
    def image(file):
        if file not in manifest:                          # serve dataset images only
            abort(404)
        return send_from_directory(DATA, file, max_age=3600)

    @app.post("/check")
    def check():
        t = time.time()
        folder, tag = request.form.get("album", ""), request.form.get("tag", "")
        if folder not in test_albums:
            return jsonify(error="Pick the claimed album from the list."), 400
        if tag and tag not in TYPES:
            return jsonify(error="Unknown uploader tag."), 400
        tmp = None
        try:
            if request.form.get("example", "") != "":
                path = DATA / examples[int(request.form["example"])]["file"]
            else:
                up = request.files.get("image")
                if up is None or not up.filename:
                    return jsonify(error="Drop an image or pick an example first."), 400
                fd, tmp = tempfile.mkstemp(suffix=Path(up.filename).suffix.lower()[:8])
                with os.fdopen(fd, "wb") as f:
                    up.save(f)
                path = Path(tmp)
            try:
                with Image.open(path) as img:
                    img.verify()
            except (UnidentifiedImageError, OSError):
                return jsonify(error="That file is not an image this demo can read (use JPEG or PNG)."), 400

            feat = checker.features(path)
            probs = checker.type_probs(feat)
            pred = max(probs, key=probs.get)
            res = checker.album_check(path, feat, folder)
            line, flagged = verdict(pred, tag, res["match"])
            b = res["best"]
            return jsonify(
                pred=pred, tag=tag, probs=[[TYPES[p], probs[p]] for p in predict.PARTS],
                score=res["score"], threshold=res["threshold"], match=bool(res["match"]),
                gallery_size=res["gallery_size"], notes=res["notes"], verdict=line, flagged=flagged,
                best={"url": f"/image/{b['file']}", "type": TYPES[b["type"]], "release": b["release_id"],
                      "details": details.get(b["release_id"], ""), "album": album_name(checker, folder)},
                ms=round((time.time() - t) * 1000))
        except SystemExit as e:                           # predict.py reports user-facing problems this way
            return jsonify(error=str(e)), 400
        finally:
            if tmp:
                os.unlink(tmp)

    return app


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Upload checker: live demo</title>
<style>
/*__STYLE__*/
/* page layout */
[hidden]{display:none !important}
.layout{display:grid;grid-template-columns:clamp(320px,32vw,440px) minmax(0,1fr);gap:var(--s3);margin:var(--s3) 0 var(--s6);align-items:start}
.k{color:var(--muted)}
.field{margin-bottom:var(--s2)}
input[type=text]{width:100%;font:inherit;font-size:15px;padding:7px 10px;border:1px solid var(--line);border-radius:var(--radius-sm);
  background:#fff;color:var(--text)}
input[type=text]:focus,select:focus{outline:2px solid var(--orange);outline-offset:0;border-color:var(--orange)}
input.invalid{border-color:var(--red);box-shadow:0 0 0 1px var(--red)}
.err{color:var(--red-text);font-size:13px;margin-top:4px}
.err:empty{display:none}

/* drop zone */
.drop{position:relative;height:230px;border:2px dashed var(--line);border-radius:var(--radius);background:var(--thumb-bg);
  display:flex;align-items:center;justify-content:center;cursor:pointer;margin-bottom:var(--s2);overflow:hidden;transition:border-color .12s}
.drop:hover,.drop.over{border-color:var(--orange)}
.drop img{max-width:100%;max-height:100%;object-fit:contain;display:none}
.drop.has img{display:block}
.drop .msg{text-align:center;color:var(--muted);font-size:15px;line-height:1.5;padding:0 var(--s3)}
.drop .msg b{color:var(--teal)}
.drop.has .msg{display:none}
.drop .src{position:absolute;left:var(--s1);bottom:var(--s1);background:rgba(255,255,255,.94);border-radius:var(--pill);
  padding:2px 10px;font-size:13px;color:var(--muted);display:none;max-width:calc(100% - 16px);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.drop.has .src{display:block}

.go{width:100%;border:0;border-radius:var(--radius-sm);background:var(--teal);color:var(--on-teal);font-size:16px;font-weight:600;
  padding:12px;cursor:pointer;transition:background .12s}
.go:hover:not(:disabled){background:var(--teal-2)}
.go:disabled{opacity:.45;cursor:not-allowed}
.go.busy{opacity:.8;cursor:progress}

/* examples */
.examples{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:var(--s1);margin-top:var(--s1)}
.ex{border:0;background:none;padding:0;cursor:pointer;text-align:left;font:inherit;color:var(--text);display:flex;flex-direction:column;justify-content:flex-start}
.ex .im{height:64px;border-radius:var(--radius-sm);background:var(--thumb-bg);display:flex;align-items:center;justify-content:center;
  overflow:hidden;outline:3px solid transparent;outline-offset:-3px;transition:outline-color .12s}
.ex img{max-width:100%;max-height:100%;object-fit:contain;display:block}
.ex:hover .im{outline-color:var(--line)}
.ex.on .im{outline-color:var(--orange)}
.ex .t{font-size:13px;font-weight:600;line-height:1.25;margin-top:4px}
.ex .w{font-size:13px;color:var(--muted);line-height:1.25}
.panel h2.exhead{margin-top:var(--s4);margin-bottom:var(--s1)}

/* result */
.result{min-height:560px;display:flex;flex-direction:column}
.empty-state{flex:1;display:flex;flex-direction:column;align-items:center;justify-content:center;color:var(--muted);text-align:center;gap:var(--s1)}
.empty-state .big{font-size:20px;color:var(--text)}
.verdict{border-radius:var(--radius-sm);padding:var(--s2) var(--s3);font-size:22px;font-weight:600;line-height:1.3;margin-bottom:var(--s3);
  border-left:6px solid var(--green);background:var(--green-bg);color:var(--text)}
.verdict.flag{border-left-color:var(--red);background:var(--red-bg)}
.verdict.error{border-left-color:var(--orange);background:var(--orange-bg);font-size:17px}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:var(--s3);margin-bottom:var(--s3)}
.fig .box{height:260px;background:var(--thumb-bg);border-radius:var(--radius-sm);display:flex;align-items:center;justify-content:center;overflow:hidden}
.fig .box img{max-width:100%;max-height:100%;object-fit:contain;display:block}
.fig .cap{margin-top:var(--s1);font-size:13px;color:var(--muted);line-height:1.4}
.fig .cap b{color:var(--text);font-size:15px;display:block}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:var(--s3)}
.sec h3{margin:0 0 var(--s2);font-size:13px;font-weight:600;letter-spacing:.6px;text-transform:uppercase;color:var(--muted)}
.pb{display:grid;grid-template-columns:70px 1fr 52px;align-items:center;gap:var(--s1);font-size:15px;height:30px}
.pb .bar{height:10px;background:var(--line);border-radius:5px;overflow:hidden}
.pb .bar i{display:block;height:100%;width:var(--w);background:var(--teal-2);border-radius:5px;transition:width .3s}
.pb.on{font-weight:700}
.pb.on .bar i{background:var(--orange)}
.pb b{font-weight:inherit;text-align:right;font-variant-numeric:tabular-nums}
.tagrow{margin-top:var(--s2);display:flex;align-items:center;justify-content:space-between;gap:var(--s1);font-size:15px}
.score{display:flex;flex-wrap:wrap;align-items:baseline;gap:4px var(--s2);margin-bottom:var(--s1)}
.score .v{font-size:36px;font-weight:300;font-variant-numeric:tabular-nums;line-height:1.1}
.score .thr{font-size:15px;white-space:nowrap}
.sbar{position:relative;height:10px;background:var(--line);border-radius:5px;margin:var(--s2) 0 var(--s1)}
.sbar i{position:absolute;left:0;top:0;bottom:0;width:var(--w);background:var(--teal-2);border-radius:5px;transition:width .3s}
.sbar .mark{position:absolute;top:-6px;bottom:-6px;width:2px;background:var(--text);left:var(--t)}
.sbar .ml{position:absolute;top:16px;transform:translateX(-50%);left:var(--t);font-size:13px;color:var(--muted);white-space:nowrap}
.snote{margin-top:var(--s4);font-size:13px;color:var(--muted);line-height:1.5}
.timing{margin-top:auto;padding-top:var(--s3);font-size:13px;color:var(--muted);text-align:right}
.result.busy .content{opacity:.45;transition:opacity .15s}
@media (max-width:1200px){.examples{grid-template-columns:repeat(3,minmax(0,1fr));row-gap:var(--s2)}}
@media (max-width:860px){.layout{grid-template-columns:1fr}.result{min-height:0}}
</style></head>
<body>
<header><div class="wrap">
  <div><h1>Upload checker: live demo</h1>
  <div class="sub">Drop an image, pick the claimed album, press Check</div></div>
  <div class="stats">
    <div class="stat"><div class="v">__NALB__</div><div class="l">test albums, never seen in training</div></div>
    <div class="stat"><div class="v">__THR__</div><div class="l">album threshold, set on validation</div></div>
  </div>
</div></header>

<main class="wrap"><div class="layout">
  <section class="panel">
    <h2>Upload</h2>
    <div class="drop" id="drop" tabindex="0" role="button" aria-label="Choose an image">
      <img id="preview" alt="">
      <div class="msg"><b>Drop an image here</b><br>or click to choose a file</div>
      <div class="src" id="src"></div>
    </div>
    <input type="file" id="file" accept="image/*" hidden>
    <div class="field"><label for="album">Claimed album</label>
      <input type="text" id="album" list="albums" placeholder="Type to search the __NALB__ test albums" autocomplete="off">
      <datalist id="albums"></datalist><div class="err" id="album-err"></div></div>
    <div class="field"><label for="tag">Uploader tag (optional)</label>
      <select id="tag"><option value="">Not given</option><option value="front">front</option><option value="back">back</option>
        <option value="medium">disc</option><option value="booklet">booklet</option></select></div>
    <button class="go" id="go" disabled>Check</button>
    <h2 class="exhead">Examples</h2>
    <div class="examples" id="examples"></div>
  </section>

  <section class="panel result" id="result">
    <div class="empty-state" id="empty"><div class="big">The result appears here</div>
      <div>Try an example on the left, or drop any album image.</div></div>
    <div class="content" id="content" hidden></div>
  </section>
</div></main>

<script type="application/json" id="boot">/*__BOOT__*/</script>
<script>
"use strict";
const B = JSON.parse(document.getElementById("boot").textContent);
const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const pct = x => x > 0 && x < 0.005 ? "<1%" : (x * 100).toFixed(0) + "%";
const byName = new Map(B.albums.map(a => [a.name, a.folder]));
const nameOf = new Map(B.albums.map(a => [a.folder, a.name]));
let state = {file: null, example: null, previewUrl: null};

$("albums").innerHTML = B.albums.map(a => `<option value="${esc(a.name)}">`).join("");
$("examples").innerHTML = B.examples.map(e => `<button class="ex" data-id="${e.id}" title="${esc(nameOf.get(e.album))}, tagged ${e.tag_label}">
  <div class="im"><img src="/image/${esc(e.file)}" alt=""></div><div class="t">${esc(e.title)}</div><div class="w">${esc(e.why)}</div></button>`).join("");

function folder() { return byName.get($("album").value.trim()) || null; }
function refresh() {
  const v = $("album").value.trim(), ok = !!folder();
  $("album").classList.toggle("invalid", v !== "" && !ok);
  $("album-err").textContent = v !== "" && !ok ? "Pick an album from the list." : "";
  $("go").disabled = !(ok && (state.file || state.example !== null));
}
function showPreview(url, label) {
  $("preview").src = url; $("drop").classList.add("has"); $("src").textContent = label;
}
function setFile(f) {
  if (!f) return;
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state = {file: f, example: null, previewUrl: URL.createObjectURL(f)};
  document.querySelectorAll(".ex").forEach(b => b.classList.remove("on"));
  showPreview(state.previewUrl, f.name); refresh();
}
function setExample(id) {
  const e = B.examples[id];
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state = {file: null, example: id, previewUrl: null};
  document.querySelectorAll(".ex").forEach(b => b.classList.toggle("on", +b.dataset.id === id));
  showPreview("/image/" + e.file, `Example: ${nameOf.get(e.album)}, tagged ${e.tag_label}`);
  $("album").value = nameOf.get(e.album); $("tag").value = e.tag; refresh();
}

$("drop").addEventListener("click", () => $("file").click());
$("drop").addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("file").click(); } });
$("file").addEventListener("change", e => setFile(e.target.files[0]));
["dragenter", "dragover"].forEach(t => $("drop").addEventListener(t, e => { e.preventDefault(); $("drop").classList.add("over"); }));
["dragleave", "drop"].forEach(t => $("drop").addEventListener(t, e => { e.preventDefault(); $("drop").classList.remove("over"); }));
$("drop").addEventListener("drop", e => setFile(e.dataTransfer.files[0]));
$("album").addEventListener("input", refresh);
$("examples").addEventListener("click", e => { const b = e.target.closest(".ex"); if (b) setExample(+b.dataset.id); });

function render(r) {
  const up = state.example !== null ? "/image/" + B.examples[state.example].file : state.previewUrl;
  const upLabel = state.example !== null ? `Example, tagged ${esc(B.examples[state.example].tag_label)}` : esc(state.file.name);
  const tagRow = r.tag
    ? `<div class="tagrow"><span><span class="k">Uploader tag</span> <b>${esc(B.types[r.tag])}</b> <span class="k">→ predicted</span> <b>${esc(B.types[r.pred])}</b></span>
       <span class="chip ${r.tag === r.pred ? "ok" : "bad"}">${r.tag === r.pred ? "agrees" : "disagrees"}</span></div>`
    : `<div class="tagrow"><span class="k">No uploader tag given</span></div>`;
  const w = Math.max(0, Math.min(1, r.score)) * 100, t = r.threshold * 100;
  $("content").innerHTML = `
    <div class="verdict ${r.flagged ? "flag" : ""}" id="verdict">${esc(r.verdict)}</div>
    <div class="pair">
      <div class="fig"><div class="box"><img src="${up}" alt=""></div><div class="cap"><b>Upload</b>${upLabel}</div></div>
      <div class="fig"><div class="box"><img src="${esc(r.best.url)}" alt=""></div>
        <div class="cap"><b>Best match in the album gallery</b>${esc(r.best.album)} · ${esc(r.best.type)}${r.best.details ? " · " + esc(r.best.details) : ""}</div></div>
    </div>
    <div class="cols">
      <div class="sec"><h3>Type</h3>
        ${r.probs.map(([n, p]) => `<div class="pb${n === B.types[r.pred] ? " on" : ""}"><span>${esc(n)}</span><span class="bar"><i style="--w:${(p * 100).toFixed(1)}%"></i></span><b>${pct(p)}</b></div>`).join("")}
        ${tagRow}</div>
      <div class="sec"><h3>Album check</h3>
        <div class="score"><span class="v" id="score">${r.score.toFixed(3)}</span><span class="thr">vs threshold ${r.threshold.toFixed(3)}</span>
          <span class="chip ${r.match ? "ok" : "bad"}" id="decision">${r.match ? "passed" : "failed"}</span></div>
        <div class="sbar"><i style="--w:${w.toFixed(1)}%"></i><span class="mark" style="--t:${t.toFixed(1)}%"></span><span class="ml" style="--t:${t.toFixed(1)}%">threshold</span></div>
        <div class="snote">Best of ${r.gallery_size} gallery images of the claimed album (cosine similarity in the trained projection).
          ${r.notes.length ? "<br>" + r.notes.map(esc).join("<br>") : ""}</div></div>
    </div>
    <div class="timing" id="timing">Checked in ${(r.ms / 1000).toFixed(2)} s</div>`;
}
function showError(msg) {
  $("content").innerHTML = `<div class="verdict error" id="verdict">${esc(msg)}</div>`;
}

$("go").addEventListener("click", async () => {
  const fd = new FormData();
  fd.append("album", folder() || ""); fd.append("tag", $("tag").value);
  if (state.example !== null) fd.append("example", state.example); else fd.append("image", state.file);
  $("go").disabled = true; $("go").classList.add("busy"); $("go").textContent = "Checking…";
  $("result").classList.add("busy");
  try {
    const res = await fetch("/check", {method: "POST", body: fd});
    const r = await res.json();
    $("empty").hidden = true; $("content").hidden = false;
    r.error ? showError(r.error) : render(r);
    if ($("result").getBoundingClientRect().top > innerHeight * 0.6) $("result").scrollIntoView({behavior: "smooth", block: "start"});
  } catch (err) {
    $("empty").hidden = true; $("content").hidden = false;
    showError("The demo server did not answer. Is 15_demo_app.py still running?");
  } finally {
    $("go").classList.remove("busy"); $("go").textContent = "Check"; $("result").classList.remove("busy"); refresh();
  }
});
refresh();
</script>
</body></html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    app = create_app()
    print(f"Open http://127.0.0.1:{args.port}  (Ctrl+C to stop)")
    app.run(host="127.0.0.1", port=args.port, threaded=False)


if __name__ == "__main__":
    main()
