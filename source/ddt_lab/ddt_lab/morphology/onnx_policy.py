# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""ONNX policy wrapper used by official DDT controller adapters."""

from __future__ import annotations

import numpy as np
import torch


class OnnxPolicy:
    """Small inference wrapper for the official DDT D1h ONNX policies."""

    def __init__(self, path: str):
        try:
            import onnxruntime as ort
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "onnxruntime is not installed in the Isaac Lab Python environment. "
                "Install it in the Python environment used to run Isaac Lab."
            ) from exc

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.session = ort.InferenceSession(path, providers=providers)
        self.input_names = [item.name for item in self.session.get_inputs()]
        self.output_name = self.session.get_outputs()[0].name
        print(f"[INFO]: Loaded ONNX policy: {path}")
        print(f"[INFO]: ONNX inputs={self.input_names}, output={self.output_name}")

    def __call__(self, obs: torch.Tensor, obs_history: torch.Tensor) -> torch.Tensor:
        inputs = {
            self.input_names[0]: obs.detach().cpu().numpy().astype(np.float32),
            self.input_names[1]: obs_history.detach().cpu().numpy().astype(np.float32),
        }
        action = self.session.run([self.output_name], inputs)[0]
        return torch.from_numpy(action).to(device=obs.device, dtype=torch.float32)

