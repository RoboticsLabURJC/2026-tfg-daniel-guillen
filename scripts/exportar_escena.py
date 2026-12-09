"""Exporta la escena completa de mjlab (robot, pinza, cámara, cubo y suelo) a un XML de MuJoCo.

Sirve de punto de partida para convertirla a SDF y usarla en Gazebo.
"""

import shutil
from pathlib import Path

import torch

import tfg  # noqa: F401  (registra las tareas del TFG en mjlab)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg


def main():
  device = "cuda:0" if torch.cuda.is_available() else "cpu"

  task_id = "Tfg-Pick-Place-Cube-Ur5e-Search"
  env_cfg = load_env_cfg(task_id, play=True)

  env_cfg.scene.num_envs = 1   # para la escena basta con un robot
  env_cfg.seed = 0

  env = ManagerBasedRlEnv(cfg=env_cfg, device=device)

  Path("gazebo/ur5e").mkdir(parents=True, exist_ok=True)
  env.scene.write(Path("gazebo/ur5e"))

  # mjlab no copia las mallas (el UR5e se carga desde fichero), así que las copiamos.
  assets = Path("gazebo/ur5e/assets")
  assets.mkdir(exist_ok=True)
  for carpeta in ["models/ur5e/assets", "models/robotiq_2f85/assets"]:
    for fichero in Path(carpeta).iterdir():
      shutil.copy(fichero, assets)

  # Versión para el conversor mjcf2sdf, que no acepta '/' en los nombres ni <frame>.
  texto = Path("gazebo/ur5e/scene.xml").read_text()
  texto = texto.replace('"robot/', '"robot_').replace('"cube/', '"cube_')
  # El único <frame> rodea la pinza y no tiene posición ni giro: quitarlo no cambia nada.
  texto = texto.replace('<frame childclass="robot_ur5e">', "").replace("</frame>", "")
  Path("gazebo/ur5e/escena_mujoco.xml").write_text(texto)


if __name__ == "__main__":
  main()
