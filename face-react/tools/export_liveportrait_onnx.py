import argparse
from pathlib import Path
import sys

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from modules.live_portrait.appearance_feature_extractor import AppearanceFeatureExtractor
from modules.live_portrait.motion_extractor import MotionExtractor
from modules.live_portrait.spade_generator import SPADEDecoder
from modules.live_portrait.stitching_retargeting_network import StitchingRetargetingNetwork
from modules.live_portrait.warping_network import WarpingNetwork
from modules.live_portrait.live_portrait_inferencer import LivePortraitInferencer
from modules.utils.paths import MODELS_DIR


class MotionOnnxWrapper(torch.nn.Module):
    def __init__(self, model: MotionExtractor):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)
        return out["pitch"], out["yaw"], out["roll"], out["t"], out["exp"], out["scale"], out["kp"]


class WarpingOnnxWrapper(torch.nn.Module):
    def __init__(self, model: WarpingNetwork):
        super().__init__()
        self.model = model

    def forward(self, feature_3d, kp_driving, kp_source):
        out = self.model(feature_3d, kp_driving=kp_driving, kp_source=kp_source)
        return out["out"], out["occlusion_map"], out["deformation"]


def load_model_config() -> dict:
    config_path = Path(__file__).resolve().parents[1] / "modules" / "config" / "models.yaml"
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)["model_params"]


def load_models(model_dir: Path, device: torch.device):
    cfg = load_model_config()

    appearance = AppearanceFeatureExtractor(**cfg["appearance_feature_extractor_params"]).to(device).eval()
    appearance = LivePortraitInferencer.load_safe_tensor(
        appearance, str(model_dir / "appearance_feature_extractor.safetensors")
    ).eval()

    motion = MotionExtractor(**cfg["motion_extractor_params"]).to(device).eval()
    motion = LivePortraitInferencer.load_safe_tensor(
        motion, str(model_dir / "motion_extractor.safetensors")
    ).eval()

    warping = WarpingNetwork(**cfg["warping_module_params"]).to(device).eval()
    warping = LivePortraitInferencer.load_safe_tensor(
        warping, str(model_dir / "warping_module.safetensors")
    ).eval()

    spade = SPADEDecoder(**cfg["spade_generator_params"]).to(device).eval()
    spade = LivePortraitInferencer.load_safe_tensor(
        spade, str(model_dir / "spade_generator.safetensors")
    ).eval()

    stitch_cfg = cfg["stitching_retargeting_module_params"]["stitching"]
    stitch = StitchingRetargetingNetwork(**stitch_cfg).to(device).eval()
    stitch = LivePortraitInferencer.load_safe_tensor(
        stitch, str(model_dir / "stitching_retargeting_module.safetensors"), True
    ).eval()

    return appearance, MotionOnnxWrapper(motion).eval(), WarpingOnnxWrapper(warping).eval(), spade, stitch


def export_one(name: str, model: torch.nn.Module, inputs: tuple, input_names: list[str], output_names: list[str], out_dir: Path, opset: int):
    out_path = out_dir / f"{name}.onnx"
    print(f"Exporting {name}: {out_path}")
    with torch.inference_mode():
        torch.onnx.export(
            model,
            inputs,
            str(out_path),
            input_names=input_names,
            output_names=output_names,
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )
    print(f"Exported {name}")
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=MODELS_DIR)
    parser.add_argument("--out-dir", default=str(Path("tools") / "onnx_tensorrt" / "onnx"))
    parser.add_argument("--opset", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    model_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    appearance, motion, warping, spade, stitch = load_models(model_dir, device)

    image = torch.randn(1, 3, 256, 256, device=device)
    feature_3d = torch.randn(1, 32, 16, 64, 64, device=device)
    kp_source = torch.randn(1, 21, 3, device=device)
    kp_driving = torch.randn(1, 21, 3, device=device)
    warped_feature = torch.randn(1, 256, 64, 64, device=device)
    stitch_input = torch.randn(1, 126, device=device)

    export_one(
        "appearance_feature_extractor",
        appearance,
        (image,),
        ["source_image"],
        ["feature_3d"],
        out_dir,
        args.opset,
    )
    export_one(
        "motion_extractor",
        motion,
        (image,),
        ["image"],
        ["pitch", "yaw", "roll", "t", "exp", "scale", "kp"],
        out_dir,
        args.opset,
    )
    export_one(
        "warping_module",
        warping,
        (feature_3d, kp_driving, kp_source),
        ["feature_3d", "kp_driving", "kp_source"],
        ["warped_feature", "occlusion_map", "deformation"],
        out_dir,
        args.opset,
    )
    export_one(
        "spade_generator",
        spade,
        (warped_feature,),
        ["feature"],
        ["image"],
        out_dir,
        args.opset,
    )
    export_one(
        "stitching_retargeting_module",
        stitch,
        (stitch_input,),
        ["stitching_feature"],
        ["delta"],
        out_dir,
        args.opset,
    )


if __name__ == "__main__":
    main()
