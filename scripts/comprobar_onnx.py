"""Comprueba que los ONNX (actor y red de giro) y construir_obs dan lo mismo que mjlab."""

import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

import tfg  # noqa: F401  (registra las tareas del TFG en mjlab)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

sys.path.insert(0, "inference")   # para encontrar inference/observaciones.py
from observaciones import construir_obs


def comprobar_onnx(task_id: str, resume_path: Path, nombre: str):
  device = "cuda:0" if torch.cuda.is_available() else "cpu"

  env_cfg = load_env_cfg(task_id, play=True)
  agent_cfg = load_rl_cfg(task_id)

  env_cfg.scene.num_envs = 1   # el ONNX acepta un robot cada vez
  env_cfg.seed = 0

  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
  venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

  runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
  runner = runner_cls(venv, asdict(agent_cfg), device=device)
  runner.load(
    str(resume_path), load_cfg={"actor": True}, strict=True, map_location=device
  )
  policy = runner.get_inference_policy(device=device)

  sesion = ort.InferenceSession(f"inference/policies/{nombre}")
  sesion_giro = ort.InferenceSession("inference/policies/red_giro.onnx")

  obs = venv.get_observations()   # observaciones del primer paso
  diferencia_max = 0.0
  diferencia_giro = 0.0
  diferencia_obs = 0.0

  with torch.no_grad():
    for paso in range(500):        # 500 pasos = 10 s
      # Acciones con PyTorch (en la GPU), pasadas a numpy.
      acciones = policy(obs)
      a_torch = acciones.cpu().numpy()

      # Acciones con ONNX: le damos "obs" y "camera" en numpy.
      a_onnx = sesion.run(None, {
        "obs": obs["actor"].cpu().numpy(),
        "camera": obs["camera"].cpu().numpy(),
      })[0]

      giro_onnx = sesion_giro.run(None, {"camera": obs["camera"].cpu().numpy()})[0]
      giro_mjlab = obs["actor"][:, 38:40].cpu().numpy()

      diferencia_max = max(diferencia_max, np.abs(a_torch - a_onnx).max())
      diferencia_giro = max(diferencia_giro, np.abs(giro_mjlab - giro_onnx).max())

      # Observaciones construidas a mano con los datos en bruto, como se hará en Gazebo.
      robot = env.scene["robot"].data
      mis_obs = construir_obs(
        robot.joint_pos[0].cpu().numpy(),                                    # ángulos
        robot.joint_vel[0].cpu().numpy(),                                    # velocidades
        env.action_manager.action[0].cpu().numpy(),                          # acción anterior
        env.command_manager.get_term("lift_height").target_pos[0].cpu().numpy(),  # destino
        obs["camera"].cpu().numpy(),                                         # imagen
        sesion_giro,
      )
      diferencia_obs = max(diferencia_obs, np.abs(mis_obs - obs["actor"].cpu().numpy()).max())

      obs, *_ = venv.step(acciones)   # el robot sigue con las acciones de PyTorch

  print(f"Diferencia máxima entre PyTorch y ONNX: {diferencia_max:.2e}")
  print(f"Diferencia máxima entre mjlab y ONNX en red de giro: {diferencia_giro:.2e}")
  print(f"Diferencia máxima en las observaciones: {diferencia_obs:.2e}")


def main():
  # Uso: comprobar_onnx.py <modelo.pt> <nombre.onnx>
  modelo = Path(sys.argv[1])
  nombre = sys.argv[2]
  comprobar_onnx("Tfg-Pick-Place-Cube-Ur5e-Search", modelo, nombre)


if __name__ == "__main__":
  main()
