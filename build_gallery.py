"""Build a local-only, portable feature pack from the supplied project figures."""
import argparse
import base64
import io
import json
import re
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image
from engine import Encoder
from metrics import evaluate_rank


def collect(folder):
    by_id = defaultdict(list)
    for path in sorted(folder.rglob("*_semantic_response.png")):
        match = re.match(r"(\d+)_c(\d+)", path.name)
        if not match:
            continue
        pid, cam = map(int, match.groups())
        # The original exporter puts the 128x256 input before all heatmaps.
        with Image.open(path) as panel:
            if panel.size != (1080, 290):
                raise ValueError(path)
            image = panel.crop((0, 0, 128, 256)).convert("RGB")
        buf = io.BytesIO()
        image.save(buf, "PNG")
        url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        by_id[pid].append(dict(pid=pid, cam=cam, image=image, src=url))
    queries, gallery = [], []
    for group in by_id.values():
        if len({x["cam"] for x in group}) > 1:
            queries.append(group.pop(0))
        gallery.extend(group)
    if not queries or not gallery:
        raise ValueError("No cross-camera pairs in the input directory")
    return queries, gallery


def measure(q, g):
    def column(items, key):
        return np.asarray([x[key] for x in items])
    dist = 1 - column(q, "vec") @ column(g, "vec").T
    cmc, ap = evaluate_rank(dist, column(q,"pid"), column(g,"pid"),
                            column(q,"cam"), column(g,"cam"), max_rank=min(10,len(g)))
    ranks = [next(i for i,j in enumerate(row,1) if g[j]["pid"] == query["pid"])
             for query,row in zip(q,np.argsort(dist,axis=1))]
    return dict(queries=len(q),gallery=len(g), rank1=float(cmc[0]),
                rank5=float(cmc[min(4,len(cmc)-1)]), mAP=float(ap), ranks=ranks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("figures", type=Path)
    q, g = collect(parser.parse_args().figures)
    model = Encoder()
    items = q + g
    for i in range(0,len(items),8):
        batch = items[i:i+8]
        results = model.encode([x.pop("image") for x in batch])
        for item, out in zip(batch,results):
            item.update(out)
    report = measure(q,g)
    print(model.device, report)
    for query in q:
        idx = next(i for i, item in enumerate(g,1) if item["pid"] == query["pid"])
        query["target"] = "G%03d" % idx
    for idx,x in enumerate(items):
        del x["pid"]
        x["id"] = ("Q%02d"%(idx+1)) if idx<len(q) else ("G%03d"%(idx-len(q)+1))
    root = Path(__file__).resolve().parent
    payload = dict(q=q,g=g,report=report)
    (root/"samples.js").write_text("window.samples="+json.dumps(payload,separators=(",",":"))+";\n", encoding="utf-8")
    (root/"results.json").write_text(json.dumps(report,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()

