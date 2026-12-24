"""Compare the pinned foreign decoders and datasets (subnoise/eval/external_versions.json) with upstream.

    python -I scripts/check_external_updates.py

For each entry: the latest commit of its watched branch on GitHub (via `gh api`) or the revision on Hugging Face,
and newer GitHub releases. Prints UPDATED where upstream moved past the pin; nothing is downloaded.
"""
import json
import subprocess
import urllib.request
from pathlib import Path

REG = Path(__file__).resolve().parents[1] / "subnoise/eval/external_versions.json"


def gh(path):
    r = subprocess.run(["gh", "api", path], capture_output=True, text=True)
    return json.loads(r.stdout) if r.returncode == 0 else None


def hf(kind, repo):
    url = f"https://huggingface.co/api/{'datasets' if kind == 'hf-dataset' else 'models'}/{repo}"
    with urllib.request.urlopen(url, timeout=30) as f:
        return json.load(f)


def main():
    reg = json.loads(REG.read_text())
    for name, e in reg.items():
        if name.startswith("_"):
            continue
        kind, _, repo = e["upstream"].partition(":")
        pin = e["commit"]
        if e.get("watch", "HEAD") is None:
            print(f"pinned   {name:26s} pin {pin[:10]}  (historical version, not watched)")
            continue
        if kind == "github":
            c = gh(f"repos/{repo}/commits/{e.get('watch', 'HEAD')}")
            head, date = (c["sha"], c["commit"]["committer"]["date"]) if c else ("?", "")
            rel = gh(f"repos/{repo}/releases/latest")
            relinfo = f", latest release {rel['tag_name']} {rel['published_at'][:10]}" if rel and "tag_name" in rel else ""
        else:
            d = hf(kind, repo)
            head, date, relinfo = d.get("sha", "?"), d.get("lastModified", ""), ""
        moved = head not in (pin, e.get("master_commit_when_fetched"))
        print(f"{'UPDATED ' if moved else 'current '} {name:26s} pin {pin[:10]}  upstream {head[:10]} {date[:10]}{relinfo}")


if __name__ == "__main__":
    main()
