"""Capture frames of page.html with headless Chrome over CDP.
usage: render_frames.py THEME OUTDIR START END PORT   (frame indices, end exclusive)
       render_frames.py THEME OUTDIR --stills t1,t2,... PORT
"""
import json, os, subprocess, sys, time, base64, urllib.request, tempfile, shutil
import websocket

HERE = os.path.dirname(os.path.abspath(__file__))
FPS = 30

def main():
    theme, out = sys.argv[1], sys.argv[2]
    if sys.argv[3] == '--stills':
        times = [float(x) for x in sys.argv[4].split(',')]; names = [f'still-{x:05.2f}.png' for x in times]; port = int(sys.argv[5])
    else:
        a, b, port = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
        times = [i / FPS for i in range(a, b)]; names = [f'f{i:05d}.png' for i in range(a, b)]
    os.makedirs(out, exist_ok=True)
    prof = tempfile.mkdtemp(prefix='chr-')
    chrome = subprocess.Popen(['google-chrome', '--headless=new', f'--remote-debugging-port={port}', f'--user-data-dir={prof}',
        '--window-size=1920,1080', '--hide-scrollbars', '--force-device-scale-factor=1', '--no-first-run', '--disable-gpu',
        '--allow-file-access-from-files', 'about:blank'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            try:
                tabs = json.load(urllib.request.urlopen(f'http://127.0.0.1:{port}/json')); break
            except Exception: time.sleep(.1)
        ws = websocket.create_connection([t for t in tabs if t['type'] == 'page'][0]['webSocketDebuggerUrl'], suppress_origin=True)
        n = [0]
        def call(method, **params):
            n[0] += 1; ws.send(json.dumps({'id': n[0], 'method': method, 'params': params}))
            while True:
                m = json.loads(ws.recv())
                if m.get('id') == n[0]:
                    if 'error' in m: raise RuntimeError(m['error'])
                    return m.get('result', {})
        call('Emulation.setDeviceMetricsOverride', width=1920, height=1080, deviceScaleFactor=1, mobile=False)
        call('Page.enable')
        call('Page.navigate', url=f'file://{HERE}/page.html?theme={theme}')
        time.sleep(.5)
        call('Runtime.evaluate', expression='document.fonts.ready.then(()=>document.fonts.check("700 40px Inter"))', awaitPromise=True)
        for t, name in zip(times, names):
            call('Runtime.evaluate', expression=f'render({t!r});new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)))', awaitPromise=True)
            img = call('Page.captureScreenshot', format='png', clip={'x': 0, 'y': 0, 'width': 1920, 'height': 1080, 'scale': 1})
            with open(os.path.join(out, name), 'wb') as f: f.write(base64.b64decode(img['data']))
    finally:
        chrome.kill(); shutil.rmtree(prof, ignore_errors=True)

main()
