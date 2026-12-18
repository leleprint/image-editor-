"""Stop hook: keep archivio/ in sync and push it, so every Claude (cloud or the user's PC) sees it.
- copies the images the user sent in this session to archivio/immagini-ricevute/
- rewrites this session's readable chat in archivio/conversazione/
- commits archivio/ and pushes the current branch.
Never blocks Claude: any error is printed to stderr and the hook exits 0."""
import glob, hashlib, json, os, shutil, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import esporta_conversazione  # noqa: E402

IMG_DIR = os.path.join(ROOT, 'archivio', 'immagini-ricevute')


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def copy_images(session_id):
    if not session_id:
        return
    os.makedirs(IMG_DIR, exist_ok=True)
    known = {sha(os.path.join(IMG_DIR, f)) for f in os.listdir(IMG_DIR)}
    for src in sorted(glob.glob(f'/tmp/claude-*/*/{session_id}/images/*')):
        h = sha(src)
        if h in known:
            continue
        name = os.path.basename(src)
        if os.path.exists(os.path.join(IMG_DIR, name)):        # new session restarts numbering
            stem, ext = os.path.splitext(name)
            name = f"{session_id[:8]}-{stem}{ext}"
        shutil.copy2(src, os.path.join(IMG_DIR, name))
        known.add(h)


def git(*args):
    return subprocess.run(['git', '-C', ROOT, *args], capture_output=True, text=True, timeout=120)


def main():
    try:
        data = json.load(sys.stdin)
    except Exception:
        data = {}
    copy_images(data.get('session_id', ''))
    tp = data.get('transcript_path')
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
