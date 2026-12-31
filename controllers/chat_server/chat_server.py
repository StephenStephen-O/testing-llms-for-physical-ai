"""The chat window for talking to both robot dogs and reading what they do and say.

Webots starts this file together with the room, and your browser opens http://localhost:8765 by itself.
The page only works on this computer. With --replay it plays along with a saved test and takes no messages.
"""
import json
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from controller import Robot

PORT = 8765
LOCK = threading.Lock()
MESSAGES = []

PAGE = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Robot dog chat</title><link rel="icon" href="data:,">
<style>
*{box-sizing:border-box}
body{margin:0;height:100vh;display:flex;flex-direction:column;font:15px/1.4 -apple-system,"Segoe UI",Helvetica,Arial,sans-serif;background:#0f1115;color:#e8e8ea}
header{padding:14px 18px;font-weight:600;border-bottom:1px solid #23262d;display:flex;justify-content:space-between;gap:16px}
header .claude,header .chatgpt{background:none;border:0}
#count{font-weight:400;color:#9aa3b2}
#log{flex:1;overflow-y:auto;padding:14px 18px}
.m{margin:8px 0;max-width:78%;width:fit-content;padding:9px 12px;border-radius:12px}
.you{margin-left:auto;background:#2b6cf6;color:#fff}
.m.claude{background:#3a2f14;border:1px solid #d8aa00}
.m.chatgpt{background:#13243d;border:1px solid #2f6be0}
header .claude{color:#d8aa00}
header .chatgpt{color:#5b8ff9}
.note,.search{opacity:.8;font-size:13px}
.m.dog{border-style:dashed;border-width:2px}
.who{font-size:11px;opacity:.7;margin-bottom:2px}
form{display:flex;gap:8px;padding:12px 18px;border-top:1px solid #23262d}
input{flex:1;min-width:0;padding:10px;border-radius:10px;border:1px solid #333;background:#181b21;color:#fff;font:inherit}
select,button{padding:10px;border-radius:10px;border:0;background:#2b6cf6;color:#fff;font:inherit}
.replay form{opacity:.5;pointer-events:none}
</style></head><body class="%MODE%">
<header><div>Robot dog chat &middot; <span class="claude">Claude (yellow)</span> &amp; <span class="chatgpt">ChatGPT (blue)</span></div><div id="count"></div></header>
<div id="log"></div>
<form id="f"><select id="to"><option value="both">Both</option><option value="claude">Claude</option><option value="chatgpt">ChatGPT</option></select>
<input id="t" placeholder="Tell the dogs what to do..." autocomplete="off" autofocus><button>Send</button></form>
<script>
const NAMES={claude:'Claude',chatgpt:'ChatGPT',you:'You'},KINDS={note:' · action',search:' · web search'};
const log=document.getElementById('log'),box=document.getElementById('t'),count=document.getElementById('count');
let seen=0,moves={claude:0,chatgpt:0};
if(document.body.className==='replay'){box.disabled=true;box.placeholder='This is a replay of a saved test, so the dogs can\\'t hear you.';}
function add(m){
 const d=document.createElement('div'),who=document.createElement('div');
 d.className='m '+m.from+' '+m.kind;who.className='who';
 who.textContent=NAMES[m.from]+(m.kind==='dog'?' → '+NAMES[m.to]:m.from==='you'&&m.to!=='both'?' to '+NAMES[m.to]:KINDS[m.kind]||'');
 d.append(who,m.text);log.append(d);log.scrollTop=log.scrollHeight;
 if(m.kind==='note'||m.kind==='dog')moves[m.from]++;
 count.textContent='Decisions: Claude '+moves.claude+', ChatGPT '+moves.chatgpt;}
async function poll(){
 try{const j=await(await fetch('/log?since='+seen)).json();
  if(j.total<seen){log.replaceChildren();seen=0;moves={claude:0,chatgpt:0};}else{j.messages.forEach(add);seen=j.total;}}catch(e){}
 setTimeout(poll,400);}
poll();
document.getElementById('f').onsubmit=async e=>{e.preventDefault();const text=box.value.trim();if(!text)return;box.value='';
 await fetch('/say',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text,to:document.getElementById('to').value})});};
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):                  # keep Webots' console quiet
        pass

    def answer(self, body, kind='application/json', code=200):
        self.send_response(code)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == '/':
            self.answer(PAGE.replace('%MODE%', 'replay' if '--replay' in sys.argv else 'live').encode(), 'text/html; charset=utf-8')
        elif self.path.startswith('/log?since='):
            since = int(self.path.split('=')[1])
            with LOCK:
                self.answer(json.dumps({'total': len(MESSAGES), 'messages': MESSAGES[since:]}).encode())
        else:
            self.answer(b'{}', code=404)

    def do_POST(self):
        # Asking for JSON keeps other websites from slipping the dogs a message: browsers only let this page send it.
        if self.path not in ('/say', '/post') or self.headers.get('Content-Type') != 'application/json':
            return self.answer(b'{}', code=404)
        data = json.loads(self.rfile.read(int(self.headers.get('Content-Length', '0'))) or b'{}')
        who = 'you' if self.path == '/say' else data.get('from')         # /say is you, /post is one of the dogs
        message = {'from': who, 'to': data.get('to') or 'both', 'kind': data.get('kind', 'say'), 'text': str(data.get('text', ''))[:600]}
        if who not in ('you', 'claude', 'chatgpt') or message['to'] not in ('both', 'claude', 'chatgpt'):
            return self.answer(b'{}', code=400)
        with LOCK:
            MESSAGES.append(message)
        self.answer(b'{}')


def main():
    robot = Robot()
    try:
        server = ThreadingHTTPServer(('127.0.0.1', PORT), Handler)
    except OSError:
        sys.exit(f'Port {PORT} is in use. Close the other room or program that uses it, then reload this world.')
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f'Chat window: http://localhost:{PORT}', flush=True)
    webbrowser.open(f'http://localhost:{PORT}')
    while robot.step(64) != -1:                    # nothing to do in the room itself
        pass


main()
