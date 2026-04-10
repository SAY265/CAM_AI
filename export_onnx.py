import torch
import argparse
from model import CropActionPredictor

def export_to_onnx(model_path="checkpoints/best_model.pth", out_path="checkpoints/action_ai.onnx"):
    """
    Export Dual-Stream CropActionPredictor sang ONNX.
    Inputs: crop (batch, 3, 224, 224) + context (batch, 3, 128, 128) + bbox (batch, 4)
    Output: (batch, 5)
    """
    print("[*] Init CropActionPredictor (Dual-Stream)...")
    model = CropActionPredictor(num_outputs=5)

    print(f"[*] Loading weights from {model_path}...")
    try:
        model.load_state_dict(torch.load(model_path, map_location='cpu', weights_only=False))
    except Exception as e:
        print(f"[!] Error: {e}")
        return

    model.eval()

    dummy_crop = torch.randn(1, 3, 224, 224)
    dummy_ctx = torch.randn(1, 3, 128, 128)
    dummy_bbox = torch.rand(1, 4)

    print("[*] Exporting to ONNX...")
    torch.onnx.export(
        model,
        (dummy_crop, dummy_ctx, dummy_bbox),
        out_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=['crop', 'context', 'bbox'],
        output_names=['output'],
        dynamic_axes={
            'crop': {0: 'batch'},
            'context': {0: 'batch'},
            'bbox': {0: 'batch'},
            'output': {0: 'batch'}
        }
    )

    print(f"[*] Done! ONNX: {out_path}")
    print(f"    Inputs: crop (batch,3,224,224) + context (batch,3,128,128) + bbox (batch,4)")
    print(f"    Output: (batch, 5)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export model to ONNX")
    parser.add_argument('--model', type=str, default='checkpoints/best_model.pth')
    parser.add_argument('--output', type=str, default='checkpoints/action_ai.onnx')
    args = parser.parse_args()
    export_to_onnx(args.model, args.output)
