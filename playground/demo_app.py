# -*- coding: utf-8 -*-
"""
발표용 데모 페이지: [테스트] / [테스트(hard)] 버튼을 누를 때마다 리뷰 10개를 새로 뽑아 4개 모델 결과를 나란히 보여 줌.
추가 설치 없이 표준 라이브러리 http.server 로 동작 (torch 는 가상환경 것 사용).

먼저 한 번:  python playground/compare_models.py prepare
실행:        python playground/demo_app.py          → 브라우저에서 http://localhost:8000
"""
import json
import random
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_models import NAMES, load_all, pick_hard, pick_normal, run_test  # noqa: E402

PORT = 8000
MODELS = load_all()
RNG = random.Random()

PAGE = """<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><title>mini GPT 테스트 페이지</title>
<style>
 body{font-family:'Malgun Gothic',sans-serif;max-width:1500px;margin:24px auto;padding:0 16px;color:#222}
 h1{font-size:22px;margin:0 0 12px}
 .btns button{font-size:16px;padding:8px 20px;margin-right:8px;border:1px solid #333;background:#fff;border-radius:6px;cursor:pointer}
 .btns button.hard{border-color:#c0392b;color:#c0392b}
 .btns button:disabled{opacity:.4}
 .opts{margin-left:16px;font-size:14px;color:#444}.opts input{width:64px;font-size:14px;padding:3px;margin:0 10px 0 3px}
 .optnote{font-size:12px;color:#888;margin-top:6px}
 .box{border:2px solid #333;border-radius:8px;padding:14px 18px;margin:18px 0 0}
 table{border-collapse:collapse;width:100%;font-size:14px}
 td,th{border-bottom:1px solid #ddd;padding:7px 8px;text-align:left;vertical-align:top}
 .tag{display:inline-block;font-size:12px;padding:1px 6px;border-radius:4px;background:#eee;margin-right:4px}
 .t-반전{background:#fde2c8}.t-부정어{background:#d6e9fb}.t-반어법{background:#e8dcf7}
 .grid{display:grid;grid-template-columns:1fr 1fr 1fr;gap:20px}
 .panel{border:2px solid #333;border-radius:8px;padding:14px 18px}
 .panel h2{font-size:17px;margin:0 0 10px}
 .ok{color:#1e8449}.ng{color:#c0392b}
 .score{margin-top:12px;font-weight:bold}
 .empty{color:#999;padding:30px 0;text-align:center}
 .gen{font-size:13px;color:#333}.gen .pr{font-weight:bold;color:#222;border:1px solid #555;border-radius:4px;padding:0 4px}
 .badge{display:inline-block;font-weight:bold;font-size:14px;padding:2px 8px;border-radius:5px}
 .b-ok{background:#d4efdf;color:#1e8449}.b-ng{background:#fadbd8;color:#c0392b}
 .sub{font-size:11px;color:#888;margin-top:2px}
 .note{font-size:12px;color:#777;margin-top:4px}
 .split{display:grid;grid-template-columns:1fr 1fr;gap:24px}
 .stats{font-size:18px}.stats td,.stats th{padding:10px 8px}
 .stats td:not(:first-child),.stats th:not(:first-child){text-align:right}
 .hint{font-size:13px;color:#666;margin:22px 2px 12px}
</style></head><body>
<h1>mini GPT 테스트 페이지</h1>
<div class="btns"><button onclick="go('normal')">테스트</button><button class="hard" onclick="go('hard')">테스트(hard)</button>
<span class="opts">temperature <input id="temp" type="number" value="0.8" step="0.1" min="0" max="2">
top-k <input id="topk" type="number" value="50" step="1" min="0">
top-p <input id="topp" type="number" value="1.0" step="0.05" min="0.05" max="1"></span>
<span id="msg"></span>
<div class="optnote">생성 설정: temperature 0 = greedy, top-k 0 = 끔, top-p 1.0 = 끔 (분류 결과에는 영향 없음)</div></div>
<div class="box" id="reviews"><div class="empty">버튼을 누르면 리뷰 10개를 무작위로 뽑음</div></div>
<div class="grid" id="grid" style="margin-top:20px"></div>
<script>
const NAMES = __NAMES__;
async function go(mode){
  document.querySelectorAll('button').forEach(b=>b.disabled=true);
  document.getElementById('msg').textContent=' 분류 중…';
  const q = '&temp='+document.getElementById('temp').value+'&topk='+document.getElementById('topk').value+'&topp='+document.getElementById('topp').value;
  const r = await (await fetch('/api/test?mode='+mode+q)).json();
  document.querySelectorAll('button').forEach(b=>b.disabled=false);
  document.getElementById('msg').textContent='';
  const hard = mode==='hard';
  let h = '<b>'+(hard?'테스트(hard)':'테스트')+'</b> — '+(hard?'반전·부정어·반어법 3,000개':'val 리뷰')+'에서 10개<table><tr><th>#</th>'+(hard?'<th>유형</th>':'')+'<th>리뷰</th></tr>';
  r.picks.forEach((p,i)=>{ h+='<tr><td>'+(i+1)+'</td>'+(hard?'<td><span class="tag t-'+p.type+'">'+p.type+'</span></td>':'')+'<td>'+esc(p.text)+'</td></tr>'; });
  let st = '<b>모델별 성능</b><table class="stats"><tr><th>모델</th><th>val loss</th><th>BPC</th><th>'+(hard?'hard 정확도':'val 2,000개 정확도')+'</th></tr>';
  for (const [key,name] of Object.entries(NAMES)){ const m = r.results[key]; if(!m) continue;
    st += '<tr><td>'+name+'</td><td>'+m.val_loss.toFixed(3)+'</td><td>'+m.bpc.toFixed(3)+'</td><td>'+((hard?m.hard_acc:m.val_acc)*100).toFixed(1)+'%</td></tr>'; }
  st += '</table>';
  document.getElementById('reviews').innerHTML = '<div class="split"><div>'+h+'</table></div><div>'+st+'</div></div>';
  let g='';
  for (const [key,name] of Object.entries(NAMES)){
    const m = r.results[key];
    g += '<div class="panel"><h2>'+name+'</h2>';
    if(!m){ g+='<div class="empty">아직 학습 전</div></div>'; continue; }
    g += '<table>';
    m.preds.forEach((p,i)=>{ const ok = p===r.picks[i].answer;
      g+='<tr><td>'+(i+1)+'</td><td style="white-space:nowrap"><span class="badge '+(ok?'b-ok':'b-ng')+'">'+(ok?'⭕ 예측 성공':'✖ 예측 실패')+'</span></td>'
        +'<td class="gen"><span class="pr">'+esc(m.prompts[i])+'</span> '+esc(m.gens[i])+'</td></tr>'; });
    g += '</table><div class="score">10개 중 '+m.hit+'개 · '+(hard?'hard '+m.hard_n.toLocaleString()+'개 정확도 '+(m.hard_acc*100).toFixed(1)+'%':'val 2,000개 정확도 '+(m.val_acc*100).toFixed(1)+'%')+'</div>'
      +(hard?'<div class="note">'+Object.entries(m.hard_by_type).map(([t,v])=>t+' '+(v*100).toFixed(1)+'%').join(' · ')+'</div>':'')+'</div>';
  }
  document.getElementById('grid').innerHTML = g;
}
function esc(s){return s.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));}
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, body, ctype):
        data = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/api/test":
            q = parse_qs(url.query)
            hard = q.get("mode", ["normal"])[0] == "hard"
            num = lambda k, d, f: f(q[k][0]) if q.get(k) and q[k][0] != "" else d
            opt = {"temperature": num("temp", 0.8, float), "top_k": num("topk", 50, int), "top_p": num("topp", 1.0, float)}
            picks = pick_hard(RNG) if hard else pick_normal(RNG)
            res = run_test(MODELS, picks, gen_seed=RNG.randrange(10**6), **opt)
            out = {"picks": [{"text": p["text"], "type": p.get("type"),
                              "answer": "긍정" if p["label"] == 1 else "부정"} for p in picks],
                   "results": res}
            self._send(json.dumps(out, ensure_ascii=False), "application/json")
        else:
            self._send(PAGE.replace("__NAMES__", json.dumps(NAMES, ensure_ascii=False)), "text/html")

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print(f"불러온 모델: {', '.join(NAMES[k] for k in MODELS)}")
    print(f"http://localhost:{PORT} 에서 실행 중 (끄려면 Ctrl+C)")
    webbrowser.open(f"http://localhost:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
