"""Construye las 40 observaciones del actor a partir de los datos en bruto del robot.

Mismo orden y mismas cuentas que mjlab (tarea Tfg-Pick-Place-Cube-Ur5e-Search):
joint_pos (14), joint_vel (14), actions (7), goal_position (3), cube_yaw_vision (2).

Solo usa numpy y onnxruntime, para poder usarlo fuera de mjlab (Gazebo, robot real).
"""

import numpy as np

# Ángulos de la postura inicial (HOME_KEYFRAME de src/tfg/ur5e_constants.py), en el
# orden de las articulaciones de mjlab: 6 del brazo, 4 de la pinza derecha y 4 de la
# izquierda (driver, coupler, spring_link, follower).
ANGULOS_INICIALES = np.array(
  [2.8392, -1.6602, 2.0153, -1.9259, -1.5708, -0.3024,
   0.3, 0.0, 0.3, -0.29,
   0.3, 0.0, 0.3, -0.29],
  dtype=np.float32,
)


def construir_obs(angulos, velocidades, ultima_accion, destino_base, imagen, sesion_giro):
  """Devuelve las 40 observaciones del actor con forma (1, 40).

  angulos y velocidades van en el orden de ANGULOS_INICIALES, e imagen ya preparada
  como en mjlab (1, 1, 32, 32).
  """
  # mjlab da los ángulos respecto a la postura inicial.
  joint_pos = angulos - ANGULOS_INICIALES
  giro = sesion_giro.run(None, {"camera": imagen})[0][0]

  obs = np.concatenate([joint_pos, velocidades, ultima_accion, destino_base, giro])
  return obs.reshape(1, 40).astype(np.float32)
