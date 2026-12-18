"""Stop hook: keep archivio/ in sync and push it, so every Claude (cloud or the user's PC) sees it.
- copies the images the user sent in this session to archivio/immagini-ricevute/
  (cloud: from the session's images folder; PC: decoded from the chat transcript)
- rewrites this session's readable chat in archivio/conversazione/
- commits archivio/ and pushes the current branch.
Never blocks Claude: any error is printed to stderr and the hook exits 0."""
import base64, glob, hashlib, json, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import esporta_conversazione  # noqa: E402

IMG_DIR = os.path.join(ROOT, 'archivio', 'immagini-ricevute')


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


EXT = {'image/jpeg': '.jpg', 'image/png': '.png', 'image/webp': '.webp', 'image/gif': '.gif'}


def save(data, name, known):
    h = hashlib.sha256(data).hexdigest()
    if h in known:
        return
    if os.path.exists(os.path.join(IMG_DIR, name)):            # a new session restarts numbering
        stem, ext = os.path.splitext(name)
        name = f"{stem}-{h[:8]}{ext}"
    with open(os.path.join(IMG_DIR, name), 'wb') as f:
        f.write(data)
    known.add(h)


def transcript_images(path):
    """Images pasted in chat, as stored inside the transcript (works on any PC)."""
    for line in open(path, encoding='utf-8'):
        if '"image"' not in line:
            continue
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if e.get('type') != 'user':
            continue
        c = (e.get('message') or {}).get('content')
        for p in c if isinstance(c, list) else []:
            src = (p.get('source') or {}) if p.get('type') == 'image' else {}
            if src.get('type') == 'base64':
                yield base64.b64decode(src['data']), EXT.get(src.get('media_type'), '.img')


def copy_images(session_id, transcript):
    if not session_id:
        return
    os.makedirs(IMG_DIR, exist_ok=True)
    known = {sha(os.path.join(IMG_DIR, f)) for f in os.listdir(IMG_DIR)}
    files = sorted(glob.glob(f'/tmp/claude-*/*/{session_id}/images/*'))   # cloud: originals kept on disk
    for src in files:
        save(open(src, 'rb').read(), os.path.basename(src), known)
    if not files and transcript and os.path.exists(transcript):          # PC: take them from the chat
        for i, (data, ext) in enumerate(transcript_images(transcript), 1):
            save(data, f"{session_id[:8]}-{i}{ext}", known)


def git(*args):
    return subprocess.run(['git', '-C', ROOT, *args], capture_output=True, text=True, timeout=120)


def main():
    try:
        data = json.load(sys.stdin)
    except Exception:
        data = {}
    tp = data.get('transcript_path')
    copy_images(data.get('session_id', ''), tp)
    if tp and os.path.exists(tp):
        esporta_conversazione.export(tp)
    git('add', 'archivio')
    if git('diff', '--cached', '--quiet', '--', 'archivio').returncode == 0:
        return
    git('commit', '-q', '-m', 'Archivio: aggiornamento automatico (chat, immagini, consegne)', '--', 'archivio')
    branch = git('rev-parse', '--abbrev-ref', 'HEAD').stdout.strip()
    for _ in range(3):
        if git('push', '-q', 'origin', branch).returncode == 0:
            return
        git('pull', '-q', '--no-rebase', '--no-edit', 'origin', branch)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:  # never block the session
        print(f'archivia: {e}', file=sys.stderr)
    sys.exit(0)
