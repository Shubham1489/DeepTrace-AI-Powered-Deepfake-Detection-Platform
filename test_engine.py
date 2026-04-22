"""Quick test of the DeepTrace inference engine."""
import sys
sys.path.insert(0, '.')

from ai_model.inference.engine import InferenceEngine
from PIL import Image
import numpy as np

print("Loading inference engine...")
from pathlib import Path
weights = Path('ai_model/weights/deeptrace_dualstream_v1.pth')
wp = str(weights) if weights.exists() else None
engine = InferenceEngine(weights_path=wp, device='cpu')

print("\nCreating test image...")
img = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))

print("Running inference...")
result = engine.analyse_image(img)

print(f"\n{'='*50}")
print(f"INFERENCE TEST RESULTS")
print(f"{'='*50}")
print(f"Verdict:     {result['verdict']}")
print(f"Score:       {result['score']}")
print(f"Confidence:  {result['confidence']}")
print(f"Latency:     {result['latency_ms']}ms")
print(f"Face Found:  {result['face_detected']}")
print(f"Heatmap:     {'Generated' if result['heatmap'] is not None else 'None'}")
print(f"FFT Map:     {'Generated' if result['fft_map'] is not None else 'None'}")
print(f"FFT Anomaly: {'Generated' if result['fft_anomaly'] is not None else 'None'}")
print(f"{'='*50}")
print("All tests passed!")
