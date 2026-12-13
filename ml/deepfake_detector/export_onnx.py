"""Write everything the website needs to web/public/models.

Reads  runs/<name>/best.pt and reports/<expert>/metrics.json (for the calibration)
Writes detector.onnx, synthetic.onnx, face.onnx, motion.onnx, models.json, reports.json

Weights are stored in half precision and widened when the model loads, which
halves the download and moves logits by 0.013 at most. 8-bit weights would
halve it again, but they shifted logits by up to 2.4 and changed 2 verdicts out
of 40, for a quarter less computing time. Not worth it.

Usage:  python -m deepfake_detector.export_onnx --synthetic pic1 --face face1 --motion motion1
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import date
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper, numpy_helper

from .paths import ASSETS, DATA, REPORTS, RUNS, WEB_MODELS

OUT = WEB_MODELS
YUNET = ASSETS / "face_detection_yunet_2023mar.onnx"
OPSET = 17


def to_onnx(net: torch.nn.Module, example: torch.Tensor, outputs: list[str], path: Path, dynamic=None, bits: int | None = None) -> None:
    """bits: store the large matrices as 4 or 8 bit integers, which the runtime multiplies without widening them."""
    torch.onnx.export(net.eval().cpu(), (example,), str(path), input_names=["input"], output_names=outputs,
                      opset_version=OPSET, dynamic_axes=dynamic, dynamo=False)
    model = onnx.load(str(path))
    if bits:
        from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
        small = MatMulNBitsQuantizer(model, bits=bits, block_size=32, is_symmetric=True, accuracy_level=4)
        small.process()
        model = small.model.model
    casts = []
    for tensor in model.graph.initializer:
        if tensor.data_type == TensorProto.FLOAT and np.prod(tensor.dims) > 64:
            name, half = tensor.name, numpy_helper.to_array(tensor).astype(np.float16)
            tensor.CopyFrom(numpy_helper.from_array(half, name + "_half"))
            casts.append(helper.make_node("Cast", [name + "_half"], [name], to=TensorProto.FLOAT))
    nodes = casts + list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def run(path: Path, x: np.ndarray) -> list[np.ndarray]:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"]).run(None, {"input": x})


def check(want: np.ndarray, path: Path, x: np.ndarray, limit: float = 0.05) -> None:
    """Refuse to ship a model that does not answer like the trained one."""
    got = np.concatenate([run(path, x[i : i + 1])[0] for i in range(len(x))])
    worst = float(np.abs(want - got).max())
    print(f"  {path.name}: largest logit difference {worst:.4f} on {len(x)} inputs")
    if worst > limit:
        raise SystemExit(f"{path.name} differs too much from the trained model ({worst:.3f} > {limit})")


def synthetic_inputs(n: int = 24) -> np.ndarray:
    from .pictures import EvalPictures, stills

    val = stills()
    val = val[val["split"] == "val"].sample(n, random_state=1)
    data = EvalPictures(val)
    return np.stack([data[i].numpy() for i in range(n)]).astype(np.float32)


def face_inputs(n: int = 64) -> np.ndarray:
    from .dataset import EvalFaces, load_manifest

    data = EvalFaces(load_manifest(["val"]).sample(n, random_state=1))
    return np.stack([data[i].numpy() for i in range(n)]).astype(np.float32)


def export_synthetic(run_name: str | None, tmp: Path) -> Path:
    from .synthetic import INPUT, SyntheticNet

    net = SyntheticNet()
    if run_name:
        net.load_state_dict(torch.load(RUNS / run_name / "best.pt", map_location="cpu", weights_only=True)["model"])
    net.eval()
    path = tmp / "synthetic.onnx"
    to_onnx(net, torch.zeros(1, 3, INPUT, INPUT), ["logit", "embedding", "map"], path)
    x = synthetic_inputs()
    with torch.inference_mode():
        check(net(torch.from_numpy(x))[0].numpy(), path, x)
    return path


def export_face(run_name: str, tmp: Path) -> Path:
    from .model import INPUT_SIZE, DeepfakeNet

    state = torch.load(RUNS / run_name / "best.pt", map_location="cpu", weights_only=True)
    net = DeepfakeNet(state["backbone"], pretrained=False)
    net.load_state_dict(state["model"])
    path = tmp / "face.onnx"
    to_onnx(net, torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE), ["logit"], path)
    x = face_inputs()
    with torch.inference_mode():
        want = net.eval()(torch.from_numpy(x)).numpy()
    check(want, path, x)
    return path


def export_motion(run_name: str, tmp: Path) -> Path:
    from .motion import FRAMES, MotionNet

    state = torch.load(RUNS / run_name / "best.pt", map_location="cpu", weights_only=True)
    net = MotionNet()
    net.load_state_dict(state["model"])
    path = tmp / "motion.onnx"
    x = torch.randn(8, FRAMES, 384)
    to_onnx(net, x[:1], ["logit"], path)
    with torch.inference_mode():
        check(net(x).numpy(), path, x.numpy())
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", help="run name; the published starting weights if left out")
    ap.add_argument("--face", help="run name")
    ap.add_argument("--motion", help="run name")
    args = ap.parse_args()
    tmp = DATA / "export"
    tmp.mkdir(parents=True, exist_ok=True)
    made = {"detector": Path(shutil.copy(YUNET, tmp / "detector.onnx")), "synthetic": export_synthetic(args.synthetic, tmp)}
    if args.face:
        made["face"] = export_face(args.face, tmp)
    if args.motion:
        made["motion"] = export_motion(args.motion, tmp)

    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.onnx"):
        old.unlink()
    models, reports = {}, {}
    for name, path in made.items():
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        # The name changes with the content, so browsers may keep a copy for ever.
        target = OUT / f"{name}-{digest[:10]}.onnx"
        shutil.copy(path, target)
        models[name] = {"url": f"/models/{target.name}", "bytes": len(data), "sha256": digest}
        report = REPORTS / name / "metrics.json"
        if report.exists():
            metrics = json.loads(report.read_text(encoding="utf-8"))
            models[name] |= metrics["calibration"] if "calibration" in metrics["calibration"] else {"calibration": metrics["calibration"]}
            reports[name] = {k: metrics[k] for k in ("test", "unseen", "per_generator", "corrupted") if k in metrics}
        print(f"{target.name}: {len(data) / 1e6:.1f} MB")
    (OUT / "models.json").write_text(json.dumps({"version": date.today().isoformat(), "models": models}, indent=2), encoding="utf-8")
    (OUT / "reports.json").write_text(json.dumps(reports), encoding="utf-8")


if __name__ == "__main__":
    main()
