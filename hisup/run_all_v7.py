# Revision runs (Dec 2026), executed inside the Kaggle commit after cell 1 has unpacked the code to /kaggle/working/hisup
# and started ollama. Blocks run in priority order; a block is skipped if it could not finish before the time limit.
# After every block, all results are copied (gzipped) to /kaggle/working/ so nothing is lost.
import subprocess, time, shutil, gzip, os, json
t0 = time.time(); LIMIT = 11.2 * 3600
W = '/kaggle/working'; LOG = f'{W}/progress_v7.txt'
def log(s):
    print(s, flush=True); open(LOG, 'a').write(s + '\n')
import urllib.request
urllib.request.urlopen('http://127.0.0.1:11434/api/tags', timeout=5)          # fail fast if the server is not up
PULLED = set()
for m in ['qwen3:4b', 'qwen3:8b', 'gemma3:4b']:
    r = subprocess.run(f'ollama pull {m}', shell=True, capture_output=True, text=True); log(f'pull {m} rc {r.returncode} {r.stderr[-200:]}')
    if r.returncode == 0: PULLED.add(m)
assert 'qwen3:4b' in PULLED and 'qwen3:8b' in PULLED, 'model pull failed'
# (mode, scen, model, seeds, temp, extra args, estimated hours)
BLOCKS = [
    ('vote', 'para', 'qwen3:4b', '100-159', 0.7, '', 0.5),
    ('vote', 'hard', 'qwen3:4b', '160-219', 0.7, '', 0.5),
    ('vote', 'hard', 'qwen3:4b', '100-129', 0.7, '--repeat 2', 0.25),
    ('vote', 'hard', 'qwen3:4b', '100-129', 0.7, '--repeat 3', 0.25),
    ('vote', 'hard', 'qwen3:4b', '100-129', 0.7, '--repeat 4', 0.25),
    ('vote', 'hard', 'gemma3:4b', '100-159', 0.7, '', 0.7),
    ('flat', 'hard', 'qwen3:8b', '100-129', 0.2, '--pv 3 --cap 60', 2.0),
    ('orllm', 'hard', 'qwen3:8b', '100-129', 0.2, '--cap 60', 2.0),
    ('flat', 'hard', 'qwen3:8b', '100-129', 0.2, '--pv 3 --cap 60 --budget 2', 2.0),
    ('extract3', 'para', 'qwen3:4b', '100-159', 0.2, '', 0.2),
    ('vote', 'para', 'qwen3:8b', '100-159', 0.7, '', 0.8),
    ('vote', 'para', 'gemma3:4b', '100-159', 0.7, '', 0.7),
    ('flat', 'hard', 'qwen3:8b', '100-109', 0.2, '--pv 3 --repeat 1', 0.7),
    ('flat', 'hard', 'qwen3:8b', '100-109', 0.2, '--pv 3 --repeat 2', 0.7),
]
OFFS = {}
def compact():
    # print every new result line in compact form to the live log (prefix COMPACT), so results can be read while running
    for d in ['s6_hard_messages', 's6_para_messages']:
        src = f'{W}/results/{d}/results.jsonl'
        if not os.path.exists(src): continue
        with open(src) as f:
            f.seek(OFFS.get(src, 0)); lines = f.readlines(); OFFS[src] = f.tell()
        for l in lines:
            r = json.loads(l); c = {'scen': d.split('_')[1], 'method': r['method'], 'seed': r['seed'], 'cost': round(r['total_cost'], 2),
                                    'fill': round(r['fill'], 4), 'bwr': round(r['bwr_cum'][-1], 3), 'maxq': max(max(x) for x in r['orders'])}
            for k in ['llm_calls', 'invalid', 'overrides', 'abstained', 'length_stops', 'filtered']:
                if k in r: c[k] = r[k]
            if 'trace' in r:
                def enc(e):
                    if 'decision' in e:                       # voted reader: decision dict or None (abstain)
                        d = e['decision']
                        return None if d is None else [d.get('action', '?')[0], d.get('event_id', -1), d.get('start'), d.get('duration'), d.get('pct')]
                    a = e.get('answer')                       # single read: raw answer
                    if not isinstance(a, dict): return None
                    return [str(a.get('action'))[0], a.get('event_id'), a.get('start_week'), a.get('duration_weeks'), a.get('demand_change_pct')]
                c['rt'] = 'v' if 'decision' in r['trace'][0] else 'x'
                c['tr'] = [[e['week'], int(e['real']), e.get('event'), enc(e)] for e in r['trace']]
            if r['method'].startswith('flat') and r['seed'] < 110: c['orders'] = [[round(v) for v in row] for row in r['orders']]
            print('COMPACT ' + json.dumps(c, separators=(',', ':')), flush=True)
def save():
    for d, name in [('s6_hard_messages', 'v7_hard'), ('s6_para_messages', 'v7_para')]:
        src = f'{W}/results/{d}/results.jsonl'
        if os.path.exists(src):
            with open(src, 'rb') as f, gzip.open(f'{W}/{name}.jsonl.gz', 'wb') as g: g.write(f.read())
for mode, scen, model, seeds, temp, extra, est in BLOCKS:
    el = time.time() - t0
    if model not in PULLED:
        log(f'SKIP (model not pulled) {mode} {scen} {model} {seeds} {extra}'); continue
    if el + est * 3600 > LIMIT:
        log(f'SKIP {mode} {scen} {model} {seeds} {extra} elapsed_h {el / 3600:.2f}'); continue
    cmd = (f'cd {W}/hisup && python -u run_exp.py eval --scen {scen} --llm {mode} --model {model} '
           f'--seeds {seeds} --temp {temp} {extra}')
    tb = time.time(); r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    lines = [l for l in r.stdout.strip().split('\n') if l and 'Warning' not in l]
    log(f'{mode} {scen} {model} {seeds} {extra} rc {r.returncode} block_h {(time.time() - tb) / 3600:.2f} '
        f'elapsed_h {(time.time() - t0) / 3600:.2f} n_lines {len(lines)} | last: {lines[-1][:150] if lines else ""}')
    if r.returncode: log(r.stderr[-1500:])
    save(); compact()
log(f'ALL DONE, total h {(time.time() - t0) / 3600:.2f}')
