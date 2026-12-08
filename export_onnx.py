import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn as nn
import torchvision
import yaml


ROOT = Path(__file__).resolve().parent
VENDOR_RTDETR_V1_ROOT = ROOT / "vendor" / "RT-DETR" / "rtdetr_pytorch"
VENDOR_RTDETR_V2_ROOT = ROOT / "vendor" / "RT-DETR" / "rtdetrv2_pytorch"
sys.path.insert(0, str(VENDOR_RTDETR_V1_ROOT))
sys.path.insert(0, str(VENDOR_RTDETR_V2_ROOT))

from src.core import YAMLConfig  # noqa: E402


def parse_cli_updates(nargs):
    if not nargs:
        return {}

    config = {}
    for entry in nargs:
        key, value = entry.split("=", 1)
        parsed_value = yaml.load(value, Loader=yaml.Loader)
        cursor = config
        parts = key.split(".")
        for part in parts[:-1]:
            if part not in cursor or not isinstance(cursor[part], dict):
                cursor[part] = {}
            cursor = cursor[part]
        cursor[parts[-1]] = parsed_value
    return config


def build_model(args):
    update_dict = parse_cli_updates(args.update)
    cfg = YAMLConfig(args.config, **update_dict)

    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        if "ema" in checkpoint:
            state = checkpoint["ema"]["module"]
        else:
            state = checkpoint["model"]
        cfg.model.load_state_dict(state)
    return cfg


class ExportModel(nn.Module):
    def __init__(self, cfg, concat_output, loss_outputs) -> None:
        super().__init__()
        self.model = cfg.model.deploy()
        self.postprocessor = cfg.postprocessor.deploy()
        self.concat_output = concat_output
        self.loss_outputs = loss_outputs

    def forward(self, images, orig_target_sizes):
        outputs = self.model(images)
        pred_logits = outputs["pred_logits"]
        pred_boxes = outputs["pred_boxes"]
        labels, boxes, scores = self.postprocessor(outputs, orig_target_sizes)

        if self.concat_output:
            scores = scores.unsqueeze(-1)
            boxes_with_score = torch.cat([boxes, scores], dim=-1)
            if self.loss_outputs:
                return labels, boxes_with_score, pred_logits, pred_boxes
            return labels, boxes_with_score

        if self.loss_outputs:
            return labels, boxes, scores, pred_logits, pred_boxes

        return labels, boxes, scores


class ClientFormatModel(nn.Module):
    def __init__(self, cfg, score_activation="softmax") -> None:
        super().__init__()
        self.score_activation = score_activation
        self.model = cfg.model.deploy()
        self.model.encoder.eval_spatial_size = None
        self.model.decoder.eval_spatial_size = None

    def forward(self, images):
        outputs = self.model(images)
        pred_logits = outputs["pred_logits"]
        pred_boxes = outputs["pred_boxes"]

        h, w = images.shape[-2], images.shape[-1]
        boxes = torchvision.ops.box_convert(pred_boxes, in_fmt="cxcywh", out_fmt="xyxy")
        scale = torch.tensor([w, h, w, h], dtype=boxes.dtype, device=boxes.device)
        boxes = boxes * scale

        if self.score_activation == "sigmoid":
            # Sigmoid-trained models (e.g. public RT-DETR COCO checkpoints): no background class.
            logits = pred_logits
            scores = torch.sigmoid(pred_logits)
        else:
            logits = pred_logits[:, :, :-1]
            scores = torch.softmax(pred_logits, dim=-1)[:, :, :-1]

        return boxes, scores, logits


def output_names(args):
    if args.concat_output and args.loss_outputs:
        return ["labels", "boxes", "pred_logits", "pred_boxes"]
    if args.concat_output:
        return ["labels", "boxes"]
    if args.loss_outputs:
        return ["labels", "boxes", "scores", "pred_logits", "pred_boxes"]
    return ["labels", "boxes", "scores"]


def dynamic_axes(args):
    axes = {
        "images": {0: "batch"},
        "orig_target_sizes": {0: "batch"},
    }
    for name in output_names(args):
        axes[name] = {0: "batch"}
    return axes


def _fix_double_constants(path):
    m = onnx.load(path)
    for node in m.graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.HasField("t") and attr.t.data_type == onnx.TensorProto.DOUBLE:
                    arr = np.array(onnx.numpy_helper.to_array(attr.t), dtype=np.float32)
                    attr.t.CopyFrom(onnx.numpy_helper.from_array(arr))
    onnx.save(m, path)


def export(args):
    cfg = build_model(args)

    if args.client_format:
        h = args.input_height or args.input_size
        w = args.input_width or args.input_size
        model = ClientFormatModel(cfg, score_activation=args.score_activation)
        model.eval()
        data = torch.rand(args.batch_size, 3, h, w)
        _ = model(data)
        export_kwargs = {}
        if args.dynamic:
            export_kwargs["dynamic_axes"] = {
                "images": {0: "batch"},
                "boxes": {0: "batch"},
                "scores": {0: "batch"},
                "logits": {0: "batch"},
            }
        torch.onnx.export(
            model,
            (data,),
            args.output_file,
            input_names=["images"],
            output_names=["boxes", "scores", "logits"],
            opset_version=16,
            verbose=False,
            do_constant_folding=True,
            **export_kwargs,
        )
        _fix_double_constants(args.output_file)
        return

    model = ExportModel(cfg, concat_output=args.concat_output, loss_outputs=args.loss_outputs)
    model.eval()

    data = torch.rand(args.batch_size, 3, args.input_size, args.input_size)
    size = torch.full((args.batch_size, 2), args.input_size, dtype=torch.long)
    _ = model(data, size)

    export_kwargs = {}
    if args.dynamic:
        export_kwargs["dynamic_axes"] = dynamic_axes(args)

    torch.onnx.export(
        model,
        (data, size),
        args.output_file,
        input_names=["images", "orig_target_sizes"],
        output_names=output_names(args),
        opset_version=16,
        verbose=False,
        do_constant_folding=True,
        **export_kwargs,
    )

    if args.check:
        import onnx

        onnx_model = onnx.load(args.output_file)
        onnx.checker.check_model(onnx_model)
        print("Check export onnx model done...")

    if args.simplify:
        import onnx
        import onnxsim

        input_shapes = {"images": data.shape, "orig_target_sizes": size.shape}
        onnx_model_simplify, check = onnxsim.simplify(
            args.output_file,
            input_shapes=input_shapes,
            dynamic_input_shape=True,
        )
        onnx.save(onnx_model_simplify, args.output_file)
        print(f"Simplify onnx model {check}...")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", "-c", type=str, required=True)
    parser.add_argument("--resume", "-r", type=str, required=False)
    parser.add_argument("--output-file", "--file-name", "-o", "-f", dest="output_file", type=str, default="model.onnx")
    parser.add_argument("--input-size", "-s", type=int, default=640)
    parser.add_argument("--batch-size", "-b", type=int, default=1)
    parser.add_argument("--check", action="store_true", default=False)
    parser.add_argument("--simplify", action="store_true", default=False)
    parser.add_argument(
        "--concat-output",
        action="store_true",
        default=False,
        help="Export labels separately and boxes with score in the last channel [x1, y1, x2, y2, score].",
    )
    parser.add_argument(
        "--loss-outputs",
        action="store_true",
        default=False,
        help="Also export raw pred_logits and pred_boxes for loss computation",
    )
    parser.add_argument("--score-activation", choices=["softmax", "sigmoid"], default="softmax",
                        help="--client-format only. softmax: softmax over classes, last class dropped as background "
                             "(default). sigmoid: per-class sigmoid, all classes kept.")
    parser.add_argument("--client-format", action="store_true", default=False,
                        help="Export in Rheinmetall client format: boxes, scores[B,N,C], logits[B,N,C]")
    parser.add_argument("--input-height", type=int, default=None,
                        help="Input image height for non-square inputs")
    parser.add_argument("--input-width", type=int, default=None,
                        help="Input image width for non-square inputs")
    parser.add_argument("--update", "-u", nargs="+", help="update yaml config")
    parser.set_defaults(dynamic=True)
    parser.add_argument(
        "--dynamic",
        dest="dynamic",
        action="store_true",
        help="Export symbolic batch axes.",
    )
    parser.add_argument(
        "--no-dynamic",
        dest="dynamic",
        action="store_false",
        help="Export fixed batch axes using --batch-size.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    export(parse_args())
