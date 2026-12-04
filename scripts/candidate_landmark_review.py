"""Prepare a local five-view landmark worksheet and validate human review input."""
import argparse
import json
from pathlib import Path

import numpy as np

from fiveview.output import png, write_json
from fiveview.geometry import registration_metrics
from fiveview.roi import file_sha, product_input, read_mask
from fiveview.types import Camera, Correspondence, VIEWS

HTML = """<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Uns_Anomaly · Surface review</title>
<style>
body{margin:0;background:#121720;color:#e8eef7;font:15px system-ui,sans-serif}
main{max-width:1500px;margin:auto;padding:26px}.bar,.legend{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin:12px 0}
h1{font-size:23px;margin:0 0 12px}input,select,textarea,button{background:#232d3b;color:#fff;border:1px solid #546274;border-radius:6px;padding:7px}
button{cursor:pointer}label{color:#c4cfe0}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,245px),1fr));gap:12px}
article{background:#1a2230;border:1px solid #344052;padding:8px;border-radius:8px}article h2{font-size:16px;margin:0 0 7px}
figure{position:relative;margin:0}img{display:block;width:100%;height:auto;cursor:crosshair}.point{pointer-events:none;position:absolute;width:12px;height:12px;border:2px solid #fff;border-radius:50%;transform:translate(-50%,-50%);box-shadow:0 0 2px 1px #000;background:#1fc6f2}
textarea{width:calc(100% - 16px);margin-top:5px}small,#status{color:#bdcadd}.swatch{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:4px}
</style>
<main>
<h1>Five-view surface review</h1>
<div class="bar"><label>Candidate <select id="candidate"></select></label>
<label>Reviewer <input id="reviewer"></label>
<label><input type="checkbox" id="overlay" checked> Overlay</label>
<label>Landmark ID <input id="landmark" value="point-1"></label>
<label>Role <select id="role"><option value="evaluation">Evaluation</option><option value="fit">Fit</option></select></label>
<button id="erase">Remove landmark</button><button id="download">Download review JSON</button></div>
<p id="status"></p>
<p>Click the same physical feature in each usable view. Give fit and evaluation features distinct IDs. Leave unverified views unknown and record the evidence separately.</p>
<div class="legend" id="legend"></div>
<div class="grid" id="views"></div>
</main>
<script id="source" type="application/json">__DATA__</script>
<script>
const source=JSON.parse(document.querySelector('#source').textContent), by=id=>document.getElementById(id);
const views=['C1','C2','C3','C4','C5'], choices=['UNKNOWN','VISIBLE','OCCLUDED_VERIFIED','OUT_OF_VIEW_VERIFIED'];
const drafts = new Map();
for(const item of source.proposals){by('candidate').add(new Option(item.candidate_id,item.candidate_id))}
for(const [name,color] of Object.entries(source.palette)){const label=document.createElement('span');const swatch=document.createElement('i');swatch.className='swatch';swatch.style.backgroundColor=color;label.append(swatch,name);by('legend').append(label)}
function selected(){return source.proposals.find(row=>row.candidate_id===by('candidate').value)}
function draft(id){if(!drafts.has(id)){drafts.set(id,{landmarks:{},views:Object.fromEntries(views.map(v=>[v,{visibility:'UNKNOWN',note:'',independent_evidence:''}]))})}return drafts.get(id)}
function draw(){
 const item=selected(), target=by('views');target.replaceChildren();if(!item)return;
 by('status').textContent=(item.review_status||item.status)+' · execution '+item.status+' · '+(item.reason||'')+' · '+item.source_id;
 const current=draft(item.candidate_id);
 for(const v of views){
  const article=document.createElement('article'), title=document.createElement('h2'), meta=document.createElement('small');
  title.textContent=v; meta.textContent='Numerical: '+item.views[v].visibility+' / '+item.views[v].registration;
  const figure=document.createElement('figure'), img=document.createElement('img');
  img.alt=v+' candidate surface';img.src=item.review_image_directory+'/'+v+'-'+(by('overlay').checked?'overlay':'original')+'.png';
  figure.append(img);const [width,height]=item.image_sizes[v];
  img.onclick=event=>{
   const id=by('landmark').value.trim();if(!id)return;const rect=img.getBoundingClientRect();
   const group=current.landmarks[id] || {role:by('role').value,points:{}};
   if(group.role!==by('role').value){alert('This ID already has a different role.');return}
   group.points[v]=[Math.min(width-1,Math.max(0,Math.floor((event.clientX-rect.left)*width/rect.width))),Math.min(height-1,Math.max(0,Math.floor((event.clientY-rect.top)*height/rect.height)))];
   current.landmarks[id]=group;draw();
  };
  for(const [id,group] of Object.entries(current.landmarks))if(group.points[v]){
    const [x,y]=group.points[v], dot=document.createElement('i');dot.className='point';dot.title=id;
    dot.style.left=(100*(x+.5)/width)+'%';dot.style.top=(100*(y+.5)/height)+'%';figure.append(dot);
  }
  const use=current.views[v], picker=document.createElement('select');picker.setAttribute('aria-label',v+' manual visibility');
  for(const choice of choices)picker.add(new Option(choice,choice));picker.value=use.visibility;picker.onchange=()=>use.visibility=picker.value;
  const note=document.createElement('textarea');note.placeholder='Surface feature or reason';note.value=use.note;note.oninput=()=>use.note=note.value;
  const evidence=document.createElement('textarea');evidence.placeholder='Independent evidence reference, if available';evidence.value=use.independent_evidence;evidence.oninput=()=>use.independent_evidence=evidence.value;
  article.append(title,figure,meta,document.createElement('br'),picker,note,evidence);target.append(article);
 }
}
by('candidate').onchange=draw;by('overlay').onchange=draw;
by('erase').onclick=()=>{delete draft(selected().candidate_id).landmarks[by('landmark').value.trim()];draw()};
by('download').onclick=()=>{
 const item=selected(), reviewer=by('reviewer').value.trim();if(!item || !reviewer){alert('Enter a reviewer name.');return}
 const body=JSON.stringify({candidate_id:item.candidate_id,reviewer,source_id:item.source_id,
  image_sha256:item.image_sha256,candidate_geometry_sha256:item.candidate_geometry_sha256,...draft(item.candidate_id)},null,2);
 const url=URL.createObjectURL(new Blob([body],{type:'application/json'}));
 const anchor=document.createElement('a');anchor.href=url;anchor.download=item.candidate_id+'-manual-review.json';anchor.click();URL.revokeObjectURL(url);
};draw();
</script>
"""


def validate_review(proposal, selection):
    identity_fields = ("candidate_id", "source_id", "image_sha256", "candidate_geometry_sha256")
    if any(k not in selection or selection[k] != proposal[k] for k in identity_fields):
        raise ValueError("Review identity differs from the original captures or proposal")
    if not isinstance(selection.get("reviewer"), str) or not selection["reviewer"].strip():
        raise ValueError("Actual reviewer required")
    if set(selection["views"]) != set(VIEWS):
        raise ValueError("Manual review must account for C1–C5")
    for view, row in selection["views"].items():
        if row["visibility"] not in ("UNKNOWN", "VISIBLE", "OCCLUDED_VERIFIED", "OUT_OF_VIEW_VERIFIED"):
            raise ValueError(f"Invalid visibility entry for {view}")
        if row["visibility"] != "UNKNOWN" and not row["note"].strip():
            raise ValueError(f"Record the observation for {view}")
        if row["visibility"] in {"OCCLUDED_VERIFIED", "OUT_OF_VIEW_VERIFIED"} and not row["independent_evidence"].strip():
            raise ValueError(f"Independent non-visibility evidence required for {view}")
    identities = {v: {"fit": [], "evaluation": []} for v in VIEWS}
    counts = {"fit": 0, "evaluation": 0}
    for ident, item in selection["landmarks"].items():
        role, points = item["role"], item["points"]
        if not ident.strip() or role not in counts or len(points) < 2 or proposal["reference_view"] not in points:
            raise ValueError("A landmark requires one role and at least two original views including the reference")
        counts[role] += 1
        for view, point in points.items():
            width, height = proposal["image_sizes"][view]
            p = np.asarray(point, dtype=float)
            if p.shape != (2,) or not np.isfinite(p).all() or (p < 0).any() or (p >= [width, height]).any():
                raise ValueError("Landmark outside original raster")
            identities[view][role].append(p)
    for view in VIEWS:
        fit, evaluation = identities[view]["fit"], identities[view]["evaluation"]
        if any(np.linalg.norm(a-b) <= 2 for a in fit for b in evaluation):
            raise ValueError(f"Fit and evaluation observations overlap in {view}")
    return {"status": "REVIEW_REQUIRED", "landmark_counts": counts,
            "reason": "Manual observations recorded. Independent numerical visibility verification is still required.",
            "generation_approved": False}


def evaluation_reprojection(output, proposal, selection, data, cache):
    """Evaluate only reviewer-designated landmarks with the pre-existing camera estimate."""
    from scripts.viewpoint_validation import cache_for_case

    product, _ = product_input(data, proposal["source_id"])
    if {c.view: file_sha(c.image) for c in product.captures} != proposal["image_sha256"]:
        raise ValueError("Original captures changed since the review worksheet was published")
    reference = proposal["reference_view"]
    cameras, _, _ = cache_for_case(cache / product.item, product, None, reference)
    if not all(view in cameras for view in VIEWS):
        raise ValueError("A matching five-view camera cache is required")
    document = output / "local_surface_reconstruction" / proposal["candidate_id"] / "manifest.json"
    camera_source = "original VGGT whole-rig camera cache"
    if proposal["candidate_geometry_sha256"]:
        if file_sha(document) != proposal["candidate_geometry_sha256"]:
            raise ValueError("Candidate geometry changed since the review worksheet was published")
        report = json.loads(document.read_text())
        for row in report.get("views", []):
            if row.get("pose_refinement_accepted"):
                view = row["view"]
                prior = cameras[view]
                cameras[view] = Camera(np.asarray(row["evaluated_extrinsic"]), prior.intrinsic,
                                       prior.depth, prior.confidence)
        camera_source = "candidate VGGT camera, using only the pre-existing recorded PnP where accepted"
    evaluated = {}
    for view in VIEWS:
        if view == reference:
            continue
        pairs = [landmark["points"] for landmark in selection["landmarks"].values()
                 if landmark["role"] == "evaluation" and view in landmark["points"]]
        first = np.array([p[reference] for p in pairs], dtype=float).reshape(-1, 2)
        second = np.array([p[view] for p in pairs], dtype=float).reshape(-1, 2)
        evaluated[view] = registration_metrics(cameras[reference], cameras[view], Correspondence(first, second))
    return {"camera_source": camera_source, "evaluation": evaluated, "points_used_for_pose_fit": 0,
            "nonvisibility_verified_by_landmarks": False}


def render_review(output, source):
    from scripts.visibility_candidate_research import PALETTE

    for item in source["proposals"]:
        local = output / "local_surface_reconstruction" / item["candidate_id"]
        mask_path, page = local / "canonical-mask.png", local / "canonical-visibility.npz"
        if not mask_path.is_file() or not page.is_file():
            continue
        report_path = local / "manifest.json"
        if file_sha(report_path) != item["candidate_geometry_sha256"]:
            raise ValueError("Candidate geometry changed since the worksheet was indexed")
        report = json.loads(report_path.read_text())
        if file_sha(page) != report["canonical_visibility_sha256"]:
            raise ValueError("Canonical visibility raster changed")
        with np.load(page, allow_pickle=False) as saved:
            vector = saved["visibility"]
        mask = read_mask(mask_path, vector.shape[:2])
        unknown = mask & (vector == 0).any(axis=2)
        png(output / "unknown_roi" / f"{item['candidate_id']}-{item['reference_view']}.png",
            unknown.astype(np.uint8) * 255)
    summary = json.loads((output / "dataset_validation.json").read_text())
    for key, field in (("exclusive_roi", "exclusive_rois"), ("shared_roi", "shared_rois")):
        write_json(output / key / "status.json", {"verified_candidates": summary[field],
                   "unverified_candidates_are_not_absent_surfaces": True})
    source["palette"] = {key: "#%02x%02x%02x" % value for key, value in PALETTE.items()}
    (output / "review.html").write_text(HTML.replace("__DATA__", json.dumps(source).replace("<", "\\u003c")),
                                        encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Candidate artifact directory")
    parser.add_argument("--review", type=Path, help="Validate downloaded review without approving generation")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--camera-cache", type=Path)
    args = parser.parse_args()
    source = json.loads((args.output / "human_review_required.json").read_text())
    if args.review:
        record = json.loads(args.review.read_text())
        matches = [row for row in source["proposals"] if row["candidate_id"] == record["candidate_id"]]
        if len(matches) != 1:
            raise ValueError("Candidate proposal not found")
        status = validate_review(matches[0], record)
        if bool(args.data) != bool(args.camera_cache):
            parser.error("Specify both --data and --camera-cache to measure held-out reprojection")
        if args.data is not None:
            status["reprojection"] = evaluation_reprojection(args.output, matches[0], record,
                                                              args.data, args.camera_cache)
        write_json(args.output / "independent_landmarks" / f"{matches[0]['candidate_id']}-manual.json",
                   {**record, "validation": status})
        return
    render_review(args.output, source)


if __name__ == "__main__":
    main()
