"""Export fixed-batch FP32 inference graphs and check them with the ONNX reference backend."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx.reference import ReferenceEvaluator

from supermimic.copilot import preprocess_depth

from .basket import DEFAULT_WEIGHTS, BasketShadow


def export_checked(
  net: torch.nn.Module,
  inputs: dict[str, torch.Tensor],
  refs: dict[str, torch.Tensor],
  path: Path,
) -> None:
  example = tuple(x[:1] for x in inputs.values())
  program = torch.onnx.export(
    net,
    example,
    dynamo=True,
    input_names=list(inputs),
    output_names=list(refs),
    opset_version=18,
  )
  graph = program.model_proto
  onnx.checker.check_model(graph, full_check=True)
  session = ReferenceEvaluator(graph)
  peak = 0.0
  for i in range(next(iter(inputs.values())).size(0)):
    feed = {k: x[i : i + 1].numpy() for k, x in inputs.items()}
    actual = session.run(list(refs), feed)
    for output, ref in zip(actual, refs.values(), strict=True):
      expected = ref[i : i + 1].numpy()
      np.testing.assert_allclose(output, expected, rtol=0, atol=1e-4, equal_nan=False)
      peak = max(peak, float(np.max(np.abs(output - expected))))
  onnx.save(graph, path)
  print(f"PASS: {path}, max_abs_error={peak:.3g}")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
  parser.add_argument("--out", type=Path, required=True, help="New output directory")
  args = parser.parse_args()
  torch.set_num_threads(1)
  model = BasketShadow(args.weights)
  with np.load(args.weights / "reference.npz", allow_pickle=False) as data:
    frames = {key: torch.from_numpy(data[key]) for key in data.files}
  args.out.mkdir(parents=True, exist_ok=False)
  export_checked(
    model.base,
    {"history": frames["history"], "goal": frames["goal"]},
    {"base": frames["base"]},
    args.out / "base.onnx",
  )
  for i, student in enumerate(model.students, 1):
    export_checked(
      student,
      {
        "depth": preprocess_depth(frames["depth_m"], *model.ranges[i - 1]),
        "proprio": frames[f"obs{i}"],
      },
      {"raw": frames[f"raw{i}"], "aux": frames[f"aux{i}"]},
      args.out / f"skill{i}.onnx",
    )


if __name__ == "__main__":
  main()
