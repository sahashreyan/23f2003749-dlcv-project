"""Stage 1: panoptic segmentation (Mask2Former Swin-T COCO) -> segments with semantic groups."""
import numpy as np, torch
from PIL import Image
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

MODEL = "facebook/mask2former-swin-tiny-coco-panoptic"

GROUPS = {
    "people": {"person"},
    "animals": {"bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"},
    "vehicles": {"bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat"},
    "furniture": {"chair", "couch", "bed", "dining table", "toilet", "bench", "tv", "refrigerator",
                  "oven", "sink", "microwave", "toaster", "table-merged", "cabinet-merged", "counter-merged",
                  "door-stuff", "shelf", "curtain", "mirror-stuff", "rug-merged"},
    "objects": {
        "traffic light", "fire hydrant", "stop sign", "parking meter",
        "backpack", "umbrella", "handbag", "tie", "suitcase",
        "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
        "baseball glove", "skateboard", "surfboard", "tennis racket",
        "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
        "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
        "potted plant", "laptop", "mouse", "remote", "keyboard", "cell phone",
        "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
    },
}


def group_of(label: str) -> str:
    for g, names in GROUPS.items():
        if label in names:
            return g
    return "background"


def segment(img: Image.Image, device="cuda"):
    proc = AutoImageProcessor.from_pretrained(MODEL)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(MODEL).to(device).half().eval()
    inp = proc(images=img, return_tensors="pt")
    inp = {k: (v.to(device).half() if v.dtype == torch.float32 else v.to(device)) for k, v in inp.items()}
    with torch.no_grad():
        out = model(**inp)
    out.class_queries_logits = out.class_queries_logits.float()
    out.masks_queries_logits = out.masks_queries_logits.float()
    res = proc.post_process_panoptic_segmentation(out, target_sizes=[img.size[::-1]],
                                                  label_ids_to_fuse=set())[0]
    seg = res["segmentation"].cpu().numpy()
    id2label = model.config.id2label
    segments = []
    for s in res["segments_info"]:
        label = id2label[s["label_id"]]
        segments.append({"mask": seg == s["id"], "label": label, "group": group_of(label),
                         "is_thing": int(s["label_id"]) < 80, "score": float(s["score"])})
    del model
    torch.cuda.empty_cache()
    return segments
