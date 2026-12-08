"""Build train/val/test COCO subsets from val2017 for the RT-DETR integration.

Category ids are remapped to RT-DETR's contiguous 0..79 label index
(mscoco_category2label order), because the integration compares the raw
annotation category_id against the model's argmax class index.
"""
import json
import random
import shutil
import sys
from pathlib import Path

src_ann, src_img, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
counts = {"train": 3000, "val": 500, "test": 500}

coco = json.load(open(src_ann))
cats = sorted(coco["categories"], key=lambda c: c["id"])
cat2label = {c["id"]: i for i, c in enumerate(cats)}
new_cats = [{"id": cat2label[c["id"]], "name": c["name"], "supercategory": c.get("supercategory", "")} for c in cats]

prefix = sys.argv[4] if len(sys.argv) > 4 else ""
available = {p.name[len(prefix):] for p in src_img.iterdir() if p.name.startswith(prefix)}
coco["images"] = [im for im in coco["images"] if im["file_name"] in available]

anns_by_img = {}
for a in coco["annotations"]:
    if a.get("iscrowd", 0):
        continue
    anns_by_img.setdefault(a["image_id"], []).append(a)

imgs = [im for im in coco["images"] if im["id"] in anns_by_img]
imgs.sort(key=lambda im: im["id"])
random.Random(0).shuffle(imgs)
need = sum(counts.values())
assert len(imgs) >= need, len(imgs)

start = 0
for split, n in counts.items():
    sel = imgs[start:start + n]
    start += n
    d = out / split / "images"
    d.mkdir(parents=True, exist_ok=True)
    out_anns = []
    for im in sel:
        shutil.copy2(src_img / (prefix + im["file_name"]), d / im["file_name"])
        for a in anns_by_img[im["id"]]:
            b = dict(a)
            b["category_id"] = cat2label[a["category_id"]]
            b.pop("segmentation", None)
            out_anns.append(b)
    js = {"info": {"description": f"COCO val2017 subset ({split})"}, "images": sel,
          "annotations": out_anns, "categories": new_cats}
    json.dump(js, open(out / split / f"annotations_{split}.json", "w"))
    print(split, len(sel), "images", len(out_anns), "annotations")
