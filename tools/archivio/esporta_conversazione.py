"""Write the readable chat (user + Claude text, no tool output) of the Claude Code session transcripts
to archivio/conversazione/conversazione-leggibile.txt.  Usage: python3 tools/archivio/esporta_conversazione.py"""
import glob, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'archivio', 'conversazione', 'conversazione-leggibile.txt')
HEAD = ("Conversazione LeLePrint con Claude (testo dei messaggi, senza immagini).\n"
        "Nota: le prime ore del 08/10/2026 (Dance Studio Bovolone, Maestra Benedetta) non sono piu' salvate;\n"
        "restano le specifiche in CLAUDE.md.\n\n")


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


rows = []
for f in glob.glob(os.path.expanduser('~/.claude/projects/*image-editor*/*.jsonl')):
    rows.extend(messages(f))
rows.sort(key=lambda r: r[0])
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, 'w', encoding='utf-8') as out:
    out.write(HEAD)
    for ts, who, txt in rows:
        out.write(f"{who}  [{ts[:16].replace('T', ' ')}]\n{txt}\n\n" + '-' * 60 + '\n\n')
print(OUT, len(rows), 'messaggi')
