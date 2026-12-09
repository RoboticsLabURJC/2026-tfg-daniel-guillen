"""Exporta el actor de un modelo entrenado a ONNX, para usarlo fuera de mjlab."""

import sys
from dataclasses import asdict
from pathlib import Path

import torch

import tfg  # noqa: F401  (registra las tareas del TFG en mjlab)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls


def export_model(task_id: str, resume_path: Path, nombre: str):
  device = "cuda:0" if torch.cuda.is_available() else "cpu"

  env_cfg = load_env_cfg(task_id, play=True)
  agent_cfg = load_rl_cfg(task_id)

  env_cfg.scene.num_envs = 1   # para exportar basta con un robot
  env_cfg.seed = 0

  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

  runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
  runner = runner_cls(venv, asdict(agent_cfg), device=device)
  runner.load(
    str(resume_path), load_cfg={"actor": True}, strict=True, map_location=device
  )

  # Guarda solo el actor (la red que decide las acciones) en inference/policies.
  runner.export_policy_to_onnx("inference/policies", nombre)
  print(f"Exportado inference/policies/{nombre}")


def main():
  # Uso: exportar_onnx.py <modelo.pt> <nombre.onnx>
  modelo = Path(sys.argv[1])
  nombre = sys.argv[2]
  export_model("Tfg-Pick-Place-Cube-Ur5e-Search", modelo, nombre)


if __name__ == "__main__":
  main()
