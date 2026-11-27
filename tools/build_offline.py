"""Bundle the static demo and its audio in a single portable HTML document."""
import argparse
import base64
import json
import mimetypes
from pathlib import Path
import re


def build(site, destination):
    assets = {}
    for path in sorted(site.rglob("*")):
        if path.suffix.lower() in {".wav", ".mp3", ".ogg", ".flac", ".m4a"}:
            data = base64.b64encode(path.read_bytes()).decode("ascii")
            mime = "audio/wav" if path.suffix == ".wav" else mimetypes.guess_type(path.name)[0]
            assets[path.relative_to(site).as_posix()] = f"data:{mime};base64,{data}"
    page = (site / "index.html").read_text(encoding="utf-8")
    page = re.sub(r'<link\b[^>]*\bhref=["\']([^"\']+\.css)["\'][^>]*>',
                  lambda m: "<style>" + (site / m[1]).read_text(encoding="utf-8") + "</style>", page)
    def script(match):
        js = (site / match[1]).read_text(encoding="utf-8")
        return "<script>" + js.replace("</script", r"<\/script") + "</script>"
    scripts = re.compile(r'<script\b[^>]*\bsrc=["\']([^"\']+\.js)["\'][^>]*>\s*</script>', re.I)
    # External deferred scripts in the head should still execute after the DOM exists.
    code = [script(match) for match in scripts.finditer(page)]
    page = scripts.sub("", page)
    blob = "<script>window.BIR_AUDIO = " + json.dumps(assets) + ";</script>"
    page = page.replace("</body>", "\n".join([blob, *code, "</body>"]))
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    build(args.site, args.destination)
