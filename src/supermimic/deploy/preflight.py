"""Read-only, hardware-free parity check for the released basket networks."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from .basket import DEFAULT_WEIGHTS, BasketShadow

INPUTS = ("depth_m", "obs1", "obs2", "history", "goal")
OUTPUTS = ("base", "raw1", "aux1", "raw2", "aux2")


def replay(
  model: BasketShadow, path: Path, repeats: int = 1
) -> tuple[dict[str, float], float]:
  """Check single-world predictions against every recorded reference frame."""
  with np.load(path, allow_pickle=False) as data:
    arrays = {key: data[key] for key in (*INPUTS, *OUTPUTS)}
  count = len(arrays["depth_m"])
  if not count or repeats < 1 or any(len(a) != count for a in arrays.values()):
    raise ValueError("Expected non-empty, equally long traces and positive repeats")
  tensors = {k: torch.from_numpy(a).to(model.device) for k, a in arrays.items()}
  maxima = dict.fromkeys(OUTPUTS, 0.0)
  elapsed = []
  model.predict(*(tensors[key][:1] for key in INPUTS))
  for _ in range(repeats):
    for index in range(count):
      args = [tensors[k][index : index + 1] for k in INPUTS]
      start = time.perf_counter()
      result = model.predict(*args)
      if model.device.type == "cuda":
        torch.cuda.synchronize(model.device)
      elapsed.append(1000 * (time.perf_counter() - start))
      for key in OUTPUTS:
        ref = tensors[key][index : index + 1]
        if result[key].shape != ref.shape:
          raise ValueError(f"Unexpected shape for {key}: {ref.shape}")
        error = (result[key] - ref).abs().max().item()
        if not np.isfinite(error) or error >= 1e-4:
          raise ValueError(f"Frame {index}: {key} max_abs_error={error}")
        maxima[key] = max(maxima[key], error)
  return maxima, float(np.percentile(elapsed, 99))


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
  parser.add_argument("--replay", type=Path, help="Default: bundled simulation sample")
  parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
  parser.add_argument("--repeats", type=int, default=1)
  args = parser.parse_args()
  torch.set_num_threads(1)
  torch.set_float32_matmul_precision("highest")
  if args.device == "cuda":
    torch.backends.cudnn.allow_tf32 = False
  model = BasketShadow(args.weights, args.device)
  path = args.replay or args.weights / "reference.npz"
  errors, p99 = replay(model, path, args.repeats)
  print(f"PASS: three checkpoint hashes and FP32 outputs ({args.device}, {path})")
  print("max_abs_error:", errors)
  print(f"Model-only P99 including input checks: {p99:.3f} ms (no SDK, camera or IK)")


if __name__ == "__main__":
  main()
