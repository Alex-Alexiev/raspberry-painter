"""Export a trained student to ONNX (BatchNorm folded, fixed 1x3x64x64 input in [0,1], RGB)."""
import sys, torch
from models import from_ckpt
name = sys.argv[1]; c = torch.load(f"ckpt/{name}.pt", map_location="cpu"); m = from_ckpt(c).eval()
torch.onnx.export(m, torch.rand(1, 3, 64, 64), f"ckpt/{name}.onnx", opset_version=17, dynamo=False, input_names=["x"], output_names=["y"])
print("wrote", f"ckpt/{name}.onnx")
