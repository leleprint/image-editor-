"""Readable chat (user + Claude text, no tool output) of every Claude Code session of this project,
one file per session: archivio/conversazione/<date>-<session>.txt.
Usage: python3 tools/archivio/esporta_conversazione.py [transcript.jsonl ...]"""
import glob, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(ROOT, 'archivio', 'conversazione')
NOTE = {'80309d77': "Nota: le prime ore del 08/10/2026 (Dance Studio Bovolone, Maestra Benedetta) non sono piu' "
                    "salvate; restano le specifiche in CLAUDE.md.\n"}


def messages(path):
    for line in open(path, encoding='utf-8'):
        try:
            e = json.loads(line)
        except ValueError:
            continue
        t, m = e.get('type'), e.get('message') or {}
        if t not in ('user', 'assistant') or e.get('isMeta'):
            continue
        c = m.get('content')
        parts = [c] if isinstance(c, str) else []
        for p in c if isinstance(c, list) else []:
            if p.get('type') == 'text':
                parts.append(p['text'])
            elif p.get('type') == 'image' and t == 'user':
                parts.append('[immagine allegata]')
        txt = '\n'.join(x for x in parts if x.strip())
        if not txt or txt.lstrip().startswith('<system-reminder>') or txt.startswith('This session is being continued'):
            continue
        yield e.get('timestamp', ''), ('TU' if t == 'user' else 'CLAUDE'), txt


def export(path):
    rows = sorted(messages(path), key=lambda r: r[0])
    if not rows:
        return None
    sid = os.path.basename(path)[:8]
    out = os.path.join(OUT_DIR, f"{rows[0][0][:10]}-{sid}.txt")
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(out, 'w', encoding='utf-8') as f:
        f.write(f"Conversazione LeLePrint con Claude, sessione {sid} (solo testo, immagini in archivio/immagini-ricevute).\n")
        f.write(NOTE.get(sid, '') + '\n')
        for ts, who, txt in rows:
            f.write(f"{who}  [{ts[:16].replace('T', ' ')}]\n{txt}\n\n" + '-' * 60 + '\n\n')
    return out


if __name__ == '__main__':
    paths = sys.argv[1:] or glob.glob(os.path.expanduser('~/.claude/projects/*image-editor*/*.jsonl'))
    for p in paths:
        print(export(p))
