"""Create a self-contained, offline contact sheet for all original v8 03/04 task IDs."""

import base64
import json
import os
from html import escape

import cv2
import h5py
from v8_normal_release_v2 import FIXED, OUT, ROOT, SKILL, read

LABELS = {
    "no_lift": "집기 실패",
    "fixed": "목표 고정",
    "review": "후보 보류",
    "caution": "경고 확인",
    "candidate": "후보 있음",
}


def frame(data, label):
    pic = base64.b64encode(data).decode("ascii")
    return f'<figure><img alt="{escape(label)}" src="data:image/jpeg;base64,{pic}"><figcaption>{escape(label)}</figcaption></figure>'


def jpeg(bgr):
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 82])
    assert ok
    return buf.tobytes()


def contact_sheet(t, episode):
    k = t["task"]
    d = OUT / "endpoints" / k
    if episode is None:
        return frame((d / "unavailable.jpg").read_bytes(), "시작 장면만 있음"), ""
    frames = []
    trial = str(episode["trial"])
    with h5py.File(ROOT / episode["file"]) as h:
        g = h[episode["episode"]]
        for index in (0, 3, 5, 7, 10):
            off = episode["offsets"][index]
            start = g["starts"][off]
            frames.append(frame(jpeg(cv2.imdecode(g["front_png"][off], cv2.IMREAD_COLOR)), f"t = {start}"))
    frames.append(frame((d / (trial + ".jpg")).read_bytes(), f'종료 · t = {episode["steps"]}'))
    post = d / (trial + "_post.jpg")
    z = read(d / "checks_v2.json")[trial]
    more = ""
    if post.exists() and z["flags"]:
        more = '<div class="supplement">' + frame(post.read_bytes(), "별도 검사 · 1초 후") + "</div>"
    if k == FIXED:
        with h5py.File(OUT / "separate_mobile_block/demonstration.h5") as f:
            images = f["images"]
            extra = [
                frame(jpeg(images[i, 0][:, :, ::-1]), label)
                for i, label in ((0, "시작"), (10, "이동 중"), (-1, "종료"))
            ]
        more += (
            '<h4>별도 환경 · 움직이는 블록 4.18cm 이동 · 원본 집계 제외</h4><div class="strip">'
            + "".join(extra)
            + "</div>"
        )
    if "max_drift_m" in z:
        more += f'<p>추가 1초 동안 최대 이동 {z["max_drift_m"]*1000:.1f}mm</p>'
    if t["target"] == "microwave":
        more += (
            "<p>내부 바닥 접촉 " + ("확인" if "destination_1_appliance_geom_7" in z["contacts"] else "미확인") + "</p>"
        )
    source = "신규" if episode["source"] == "new" else "기존"
    replay = "상태열 일치" if episode["exact"] else "종료 판정만 일치"
    more += f'<details><summary>{source} 시연 · trial {trial} · {replay}</summary><code>{escape(episode["file"])} / {escape(episode["episode"])}</code></details>'
    return "".join(frames), more


def card(t, e):
    strip, more = contact_sheet(t, e)
    k = t["task"]
    status = t["status"]
    note = f'<p class="note">{escape(t["note"])}</p>' if t["note"] else ""
    keywords = " ".join(
        str(t[field])
        for field in ("task", "track_b", "request", "actor", "target", "track_a_en", "track_b_en", "note", "mode")
    )
    skill = SKILL.get(t["mode"], "집기 검증 실패")
    return f"""<article data-key="{escape(keywords.lower(),quote=True)}" data-role="{t['role']}" data-status="{status}" data-new="{int(t["legacy"]==0)}">
    <div class="meta"><span class="tag {status}">{LABELS[status]}</span><b>{k}</b>
    <span>기존 {t['legacy']} · 신규 {t['added']} · 학습 후보 {t['recommended']} · 경고 없는 후보 {t['unflagged']}</span></div>
    <h3>{escape(t['request'])}</h3>
    <p lang="en"><b>A</b> {escape(t['track_a_en'])}<br><b>B</b> {escape(t['track_b_en'])}</p>
    <p>{skill}</p>{note}<div class="strip">{strip}</div>{more}</article>"""


def main():
    cv2.setNumThreads(1)
    tasks = read(OUT / "tasks.json")
    s = read(OUT / "summary.json")
    eps = {(r["task"], r["trial"]): r for r in map(json.loads, (OUT / "episodes.jsonl").read_text().splitlines())}
    dst = OUT / "review.html"
    temp = dst.with_suffix(".tmp")
    keep = s["manifests"]["recommended"]
    with temp.open("w", encoding="utf-8") as f:
        f.write(
            """<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>v8 정상 시연 검토 · 03 / 04</title>
<style>
*{box-sizing:border-box}body{margin:0;font:15px/1.56 system-ui,sans-serif;color:#182b36;background:#f3f5f6;word-break:keep-all}
header{background:#142e3c;color:#fff;padding:30px 0 20px}section,main{margin:auto;width:min(1150px,94%)}h1{font-size:clamp(23px,4vw,34px);margin:5px 0}
header small{color:#9eddcf;letter-spacing:.12em;font-weight:700}header p{color:#dfe9ee;max-width:900px}strong{color:#a4e5d8}
nav{position:sticky;top:0;background:#fff;z-index:5;border-bottom:1px solid #d8e3e7;padding:10px 0}
nav section,.meta{display:flex;flex-wrap:wrap;gap:8px;align-items:center}input,select,button{font:inherit;border-radius:7px;border:1px solid #cbd7df;background:#fff;color:#1a3446;padding:7px 10px}
input{flex:1;min-width:140px}button,select,summary,img{cursor:pointer}button:disabled{opacity:.4}article{background:white;border-radius:12px;border:1px solid #dae3e6;margin:17px 0;padding:19px}
h3{margin:8px 0;font-size:20px}p{margin:6px 0}article p,details,.meta{color:#506572}article b,.meta b{color:#1c3749}
.tag{padding:3px 10px;border-radius:6px;font-size:13px;font-weight:700;background:#fce6e1;color:#952f28}
.candidate{background:#d5f2eb;color:#146654}.caution{color:#815716;background:#fef1d0}
.note{color:#8a4915}.strip{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:6px;margin:12px 0}
figure{margin:0;text-align:center}img{display:block;width:100%;height:auto;border-radius:6px}figcaption{font:12px/2 system-ui;color:#536673}
code{overflow-wrap:anywhere}details{font-size:13px}dialog{border:none;border-radius:10px;padding:12px;width:min(445px,90vw)}dialog::backdrop{background:#102635b5}
.supplement{width:160px}footer{padding:15px;text-align:center;color:#506572}
@media(max-width:740px){.strip{grid-template-columns:repeat(3,1fr)}nav{position:static}article{padding:11px}.meta{font-size:13px}input{flex-basis:100%}}
</style></head><body><header><section><small>LIBERO　/　V8　/　SCRIPTED TEACHER</small>
<h1>정상 과제 03 · 04 시연 검토</h1>"""
        )
        f.write(
            f"""<p>420개 과제 중 기존 동작 기준을 통과한 과제 <strong>{s["manifests"]["motor"]["tasks"]}개</strong> · 추가 검사를 통과한 후보 <strong>{keep["tasks"]}개 과제 / {keep["episodes"]:,}개 시연</strong></p>
<p>과제마다 대표 시연 한 개를 표시합니다. A와 B는 같은 움직임에 연결된 두 지시입니다. 이미지의 t는 제어 시점이며 마지막 사진은 실제 종료 상태입니다. 사진을 누르면 확대됩니다.</p>
<p>접촉·기울이기·전달 위치 도달은 동작을 확인하는 지표입니다. 절단·가열·액체 유동·인수 등 실제 효과까지 검증한 것은 아닙니다. 경고 확인은 남은 후보 모두에 추가 검토 사항이 있는 경우입니다.</p></section></header>"""
        )
        f.write(
            """<nav><section><select id="status" aria-label="후보 상태">
<option value="all">전체 과제</option><option value="hold">학습 후보 없음</option><option value="caution">경고 확인</option><option value="candidate">경고 없는 후보 있음</option>
<option value="new">기존 시연 없던 과제</option><option value="blocked">원본 환경 제약</option></select>
<select id="role" aria-label="과제 역할"><option value="all">03 + 04</option><option>03</option><option>04</option></select>
<input type="search" placeholder="과제 번호, 물체, 지시 검색" aria-label="검색"><span id="count"></span>
<button id="prev">이전</button><button id="next">다음</button></section></nav>
<main id="results"></main><footer>각 검사의 원본 수치는 tasks.tsv와 episodes.jsonl에 있습니다.</footer>
<dialog><img alt="확대 장면"><button>닫기</button></dialog>
<template id="entries">"""
        )
        for t in tasks:
            f.write(card(t, eps.get((t["task"], t["representative"]))))
        f.write(
            """</template><script>
const q=s=>document.querySelector(s), rows=Array.from(q('#entries').content.children), per=16;
let page=0;
function draw(reset=true){
 if(reset)page=0;
 const s=q('#status').value,r=q('#role').value,x=q('input').value.trim().toLowerCase();
 const filtered=rows.filter(a=>{
   const v=a.dataset;
   const status=s==='all'||s===v.status||(s==='new'&&v.new==='1')||(s==='hold'&&['fixed','review','no_lift'].includes(v.status))||(s==='blocked'&&['fixed','no_lift'].includes(v.status));
   return status&&(r==='all'||r===v.role)&&v.key.includes(x);
 });
 const start=page*per,n=filtered.length;
 q('main').replaceChildren(...filtered.slice(start,start+per).map(e=>e.cloneNode(true)));
 q('#count').textContent=n?(start+1)+'–'+Math.min(start+per,n)+' / '+n:'검색 결과 없음';
 q('#prev').disabled=!page;
 q('#next').disabled=start+per>=n;
}
q('input').oninput=()=>draw();
for(const e of document.querySelectorAll('select'))e.onchange=()=>draw();
for(const [id,d] of [['#prev',-1],['#next',1]])q(id).onclick=()=>{page+=d;draw(false);window.scrollTo(0,0)};
q('main').onclick=e=>{if(e.target.matches('img')){q('dialog img').src=e.target.src;q('dialog').showModal()}};
q('dialog').onclick=()=>q('dialog').close();
draw();
</script></body></html>"""
        )
    os.replace(temp, dst)
    print(dst, len(tasks), dst.stat().st_size)


if __name__ == "__main__":
    main()
