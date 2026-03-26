"""Demo: Multimodal ambivalence/hesitancy recognition pipeline."""

import torch

from leya.config import SEEDS, FusionConfig
from leya.ensemble import ensemble_predictions
from leya.evaluation import macro_f1
from leya.extractors.audio import AudioExtractor
from leya.extractors.face import FaceExtractor
from leya.extractors.scene import SceneExtractor
from leya.extractors.text import TextExtractor
from leya.fusion.prototype import PrototypeAugmentedFusion, compute_combined_loss


def main():
    torch.manual_seed(42)
    B = 8

    print("=" * 60)
    print("ABAW10-BAH: Multimodal Ambivalence/Hesitancy Recognition")
    print("=" * 60)

    # 1. Feature extractors
    print("\n1. Feature Extractors")
    scene = SceneExtractor()
    face = FaceExtractor()
    audio = AudioExtractor()
    text = TextExtractor()
    print(f"   Scene: input (B,3,16,224,224) -> ({scene.output_dim},)")
    print(f"   Face:  input (B,30,1280) -> ({face.output_dim},)")
    print(f"   Audio: input (B,T,1024) -> ({audio.output_dim},)")
    print(f"   Text:  input (B,768) -> ({text.output_dim},)")

    # 2. Extract features (synthetic)
    print("\n2. Extracting features (synthetic data)")
    scene_feat = scene(torch.randn(B, 3, 16, 224, 224))
    face_feat = face(torch.randn(B, 30, 1280))
    audio_feat = audio(torch.randn(B, 50, 1024))
    text_feat = text(torch.randn(B, 768))
    features = [scene_feat, face_feat, audio_feat, text_feat]
    print(f"   Shapes: {[f.shape for f in features]}")

    # 3. Prototype-augmented fusion
    print("\n3. Prototype-Augmented Fusion")
    cfg = FusionConfig()
    dims = [scene.output_dim, face.output_dim, audio.output_dim, text.output_dim]
    model = PrototypeAugmentedFusion(dims, cfg)
    params = sum(p.numel() for p in model.parameters())
    print(f"   Fusion model parameters: {params:,}")
    print(f"   Prototypes: {cfg.num_classes} classes x {cfg.num_prototypes_per_class} per class")

    targets = torch.randint(0, 2, (B,))
    out = model([f.detach() for f in features])
    loss = compute_combined_loss(out, targets, cfg)
    print(f"   Loss: {loss.item():.4f}")

    # 4. Ensemble of 5 models
    print(f"\n4. Ensemble (5 seeds: {SEEDS})")
    all_logits = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        m = PrototypeAugmentedFusion(dims, cfg)
        with torch.no_grad():
            o = m([f.detach() for f in features])
        all_logits.append(o["logits"])

    preds, probs = ensemble_predictions(all_logits)
    mf1 = macro_f1(preds, targets)
    print(f"   Ensemble predictions: {preds.tolist()}")
    print(f"   Macro F1: {mf1:.4f}")
    print("   (Paper best: 71.43% test MF1)")

    print("\nDemo complete.")


if __name__ == "__main__":
    main()
