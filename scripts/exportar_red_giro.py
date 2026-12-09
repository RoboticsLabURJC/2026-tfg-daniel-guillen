"""Exporta la red de visión (giro del cubo) a ONNX, para usarla fuera de mjlab."""

import torch

from tfg.red_giro import RedGiro

PESOS = "src/tfg/red_giro.pt"
SALIDA = "inference/policies/red_giro.onnx"

red = RedGiro()
red.load_state_dict(torch.load(PESOS, map_location="cpu", weights_only=True))
red.eval()

ejemplo = torch.zeros(1, 1, 32, 32)

torch.onnx.export(
  red, ejemplo, SALIDA,
  input_names=["camera"], output_names=["giro"],
  dynamo=False,
)
print(f"Exportado {SALIDA}")
