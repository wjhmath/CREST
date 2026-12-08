"""Run the tutorial cells with the active Python environment and export notebook and standalone HTML."""
import html
import json
import os
from pathlib import Path
import re
import sys
import tempfile

from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager

here = Path(__file__).resolve().parent
source = here / "notebook_cells.py"
figure_dir = here / "example_output"


def split_cells():
    parts = re.split(r"(?m)^# %%([^\n]*)\n", source.read_text(encoding="utf-8"))
    if parts[0].strip():
        raise ValueError("first line has to start a cell")
    cells = []
    for tag, text in zip(parts[1::2], parts[2::2]):
        if tag.strip() == "[markdown]":
            rows = text.strip().splitlines()
            if any(not line.startswith("#") for line in rows):
                raise ValueError("a Markdown cell contains executable text")
            text = "\n".join([rows[0], *(line[2:] if line.startswith("# ") else "" for line in rows[1:])])
            cells.append({"cell_type": "markdown", "source": text.splitlines(keepends=True)})
        else:
            cells.append({"cell_type": "code", "source": text.strip().splitlines(keepends=True)})
    return [
        {**cell, "id": f"spatial-{i:02}", "metadata": {}}
        for i, cell in enumerate(cells, 1)
    ]


def execute_cells(cells):
    data_root = os.environ.get("CREST_DATA_ROOT", "")
    if not data_root.strip():
        raise ValueError("Set CREST_DATA_ROOT to the extracted input directory.")
    data_root = Path(data_root).expanduser().resolve()
    with tempfile.TemporaryDirectory(prefix=".crest_kernel_", dir=here) as temporary:
        tmp = Path(temporary)
        kernels = tmp / "kernels"
        spec = kernels / "crest-f7"
        spec.mkdir(parents=True)
        config = {
            "argv": [sys.executable, "-I", "-B", "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "CREST Figure 7 tutorial",
            "language": "python",
        }
        (spec / "kernel.json").write_text(json.dumps(config), encoding="utf-8")
        manager = KernelManager(kernel_name="crest-f7", connection_file=str(tmp / "connection.json"),
                                kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernels)], ensure_native_kernel=False))
        env = dict(os.environ, CREST_DATA_ROOT=str(data_root), CREST_TUTORIAL_OUTPUT=str(figure_dir),
                   IPYTHONDIR=str(tmp / "ipython"), JUPYTER_RUNTIME_DIR=str(tmp),
                   MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        with (tmp / "kernel.log").open("w", encoding="utf-8") as log:
            manager.start_kernel(env=env, cwd=str(here), stdout=log, stderr=log)
            client = manager.client()
            client.start_channels()
            try:
                client.wait_for_ready(timeout=40)
                for cell in cells:
                    if cell["cell_type"] == "code":
                        evaluate(client, cell)
            except Exception:
                print((tmp / "kernel.log").read_text(encoding="utf-8"), file=sys.stderr)
                raise
            finally:
                client.stop_channels()
                manager.shutdown_kernel(now=True)


def evaluate(client, cell):
    code = "".join(cell["source"])
    request_id = client.execute(code, allow_stdin=False, stop_on_error=True)
    outputs = []
    while True:
        message = client.get_iopub_msg(timeout=120)
        if message.get("parent_header", {}).get("msg_id") != request_id:
            continue
        kind, data = message["msg_type"], message["content"]
        if kind == "status" and data["execution_state"] == "idle":
            break
        if kind == "stream":
            outputs.append({"output_type": "stream", "name": data["name"], "text": data["text"].replace(str(here) + "/", "")})
        elif kind == "display_data":
            outputs.append({"output_type": "display_data", "data": data["data"], "metadata": data["metadata"]})
        elif kind == "error":
            raise RuntimeError(f"{cell['id']} {data['ename']}: {data['evalue']}")
    while True:
        reply = client.get_shell_msg(timeout=20)
        if reply.get("parent_header", {}).get("msg_id") == request_id:
            break
    if reply["content"]["status"] != "ok":
        raise RuntimeError(f"{cell['id']} failed: {reply['content']}")
    cell["execution_count"] = reply["content"]["execution_count"]
    cell["outputs"] = outputs


def inline(text):
    pieces = re.split(r"(\x60[^\x60\n]+\x60|\[[^\]\n]+\]\(https://[^)\s]+\))", text)
    result = []
    for item in pieces:
        if item.startswith(chr(96)):
            result.append(f"<code>{html.escape(item[1:-1])}</code>")
        elif item.startswith("[") and re.fullmatch(r"\[[^\]\n]+\]\(https://[^)\s]+\)", item):
            label, url = item[1:-1].split("](", 1)
            result.append(f'<a href="{html.escape(url, quote=True)}">{html.escape(label)}</a>')
        else:
            result.append(html.escape(item))
    return "".join(result)


def add_markdown(block, nav):
    lines = block.splitlines()
    title = lines[0]
    if title.startswith("# "):
        result = [f"<h1>{inline(title[2:])}</h1>"]
    elif title.startswith("## "):
        anchor = f"step-{len(nav) + 1}"
        nav.append((anchor, title[3:]))
        result = [f'<h2 id="{anchor}">{inline(title[3:])}</h2>']
    else:
        raise ValueError(f"Unrecognized tutorial heading {title}")
    chunks = re.split(r"(\x60{3}bash\n.*?\n\x60{3})", "\n".join(lines[1:]).strip(), flags=re.S)
    for chunk in chunks:
        if chunk.startswith(chr(96) * 3):
            result.append(f"<pre><code>{html.escape(chunk.split(chr(10), 1)[1][:-4])}</code></pre>")
        else:
            result.extend(f"<p>{inline(' '.join(para.splitlines()))}</p>" for para in chunk.strip().split("\n\n") if para.strip())
    return result


def render_html(cells):
    nav, sections = [], []
    captions = iter(("Full-section centroids with dashed outlines marking the saved windows.",
                     "Centroids in both saved windows, with 100 µm scale bars."))
    for cell in cells:
        text = "".join(cell["source"])
        if cell["cell_type"] == "markdown":
            sections.extend(add_markdown(text, nav))
        else:
            sections.append(f"<pre><code>{html.escape(text)}</code></pre>")
            for output in cell["outputs"]:
                if output["output_type"] == "stream":
                    sections.append(f'<pre class="output">{html.escape(output["text"])}</pre>')
                elif "image/png" in output["data"]:
                    caption = next(captions)
                    sections.append(f'<figure><img alt="{html.escape(caption)}" src="data:image/png;base64,{output["data"]["image/png"]}"><figcaption>{html.escape(caption)}</figcaption></figure>')
    menu = "\n".join(f'<a href="#{anchor}">{html.escape(label)}</a>' for anchor, label in nav)
    styles = """
:root { color-scheme: light; --ink:#223746; --line:#d4dce3; --blue:#1b6573; }
*{box-sizing:border-box}
body{margin:0;background:#f6f8fa;color:var(--ink);font:16px/1.75 system-ui,-apple-system,sans-serif}
.layout{display:grid;grid-template-columns:250px minmax(0,950px);max-width:1250px;margin:auto;gap:32px;padding:35px 24px 80px}
aside{align-self:start;position:sticky;top:24px;padding:17px 12px;border-top:3px solid #1b6573}
nav a{display:block;padding:6px 3px;color:var(--blue);text-decoration:none}
a{color:var(--blue)} a:hover{text-decoration:underline}
main{padding:30px 46px 55px;background:white;border:1px solid var(--line);min-width:0}
h1{font-size:2.25rem;line-height:1.35;margin:0 0 22px}
h2{font-size:1.5rem;margin:45px 0 12px;border-bottom:1px solid var(--line);padding-bottom:7px;scroll-margin-top:15px}
p{margin:12px 0}
pre{margin:15px 0;overflow:auto;padding:14px 16px;background:#f1f5f8;border-left:3px solid #8faeb8;font:13px/1.55 ui-monospace,Menlo,monospace}
.output{background:#edf7f5;border-color:#26877f;color:#143e47}
p code{background:#eff4f6;padding:.16em .25em;overflow-wrap:anywhere}
figure{margin:22px 0;padding:13px;border:1px solid var(--line)}
img{display:block;width:100%;height:auto}
figcaption{font-size:.87rem;color:#526976;margin:6px 0 0}
@media(max-width:850px){.layout{display:block;padding:10px} aside{position:static;padding:12px} main{padding:20px} h1{font-size:1.8rem}}
"""
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>CREST Figure 7 | Mouse brain spatial plots</title><style>' + styles +
        '</style></head><body><div class="layout"><aside><nav aria-label="Tutorial sections">' +
        menu + '</nav></aside><main>' + "\n".join(sections) + '</main></div></body></html>\n'
    )


def main():
    cells = split_cells()
    execute_cells(cells)
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": ".".join(map(str, sys.version_info[:3])),
                              "file_extension": ".py", "mimetype": "text/x-python"},
        },
        "nbformat": 4, "nbformat_minor": 5,
    }
    image_count = sum("image/png" in item.get("data", {}) for cell in cells for item in cell.get("outputs", []))
    if image_count != 2:
        raise ValueError(f"Expected both notebook image outputs, found {image_count}")
    checks = json.loads((figure_dir / "tutorial_validation.json").read_text(encoding="utf-8"))
    if checks["status"] != "PASS":
        raise RuntimeError("The tutorial did not pass its numeric checks")
    (here / "figure_07_spatial.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (here / "figure_07_spatial.html").write_text(render_html(cells), encoding="utf-8")
    print(f"Verified notebook and HTML: {len(cells)} cells, {image_count} images")
    print({"cells": checks["cells"], "roi_counts": checks["roi_counts"]})


if __name__ == "__main__":
    main()

