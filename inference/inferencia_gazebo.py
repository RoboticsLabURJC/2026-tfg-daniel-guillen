"""Prueba en Gazebo la red entrenada en mjlab (sin ROS, con gz-transport)."""

import math
import time

import numpy as np
import onnxruntime as ort
from gz.msgs.boolean_pb2 import Boolean
from gz.msgs.double_pb2 import Double
from gz.msgs.image_pb2 import Image
from gz.msgs.model_pb2 import Model
from gz.msgs.pose_pb2 import Pose
from gz.msgs.world_control_pb2 import WorldControl
from gz.transport import Node

from observaciones import ANGULOS_INICIALES, construir_obs

RED_ACTOR = "inference/policies/ur5e_busqueda.onnx"
RED_GIRO = "inference/policies/red_giro.onnx"

TOPIC_CAMARA = "/ur5e/camara"
TOPIC_ARTICULACIONES = "/world/default/model/model_for_robot_mocap_base/joint_state"

# En el orden de mjlab (el mismo que ANGULOS_INICIALES).
ARTICULACIONES = [
  "joint_robot_shoulder_pan_joint",
  "joint_robot_shoulder_lift_joint",
  "joint_robot_elbow_joint",
  "joint_robot_wrist_1_joint",
  "joint_robot_wrist_2_joint",
  "joint_robot_wrist_3_joint",
  "joint_robot_gripper_right_driver_joint",
  "joint_robot_gripper_right_coupler_joint",
  "joint_robot_gripper_right_spring_link_joint",
  "joint_robot_gripper_right_follower_joint",
  "joint_robot_gripper_left_driver_joint",
  "joint_robot_gripper_left_coupler_joint",
  "joint_robot_gripper_left_spring_link_joint",
  "joint_robot_gripper_left_follower_joint",
]

TOPICS_BRAZO = [
  "/ur5e/shoulder_pan_joint/cmd_pos",
  "/ur5e/shoulder_lift_joint/cmd_pos",
  "/ur5e/elbow_joint/cmd_pos",
  "/ur5e/wrist_1_joint/cmd_pos",
  "/ur5e/wrist_2_joint/cmd_pos",
  "/ur5e/wrist_3_joint/cmd_pos",
]

TOPIC_PINZA = "/ur5e/gripper/cmd_pos"
TOPIC_SPRING_LINK = "/ur5e/gripper/spring_link/cmd_pos"
TOPIC_FOLLOWER = "/ur5e/gripper/follower/cmd_pos"
TOPIC_COUPLER = "/ur5e/gripper/coupler/cmd_pos"

# UR5E_ACTION_SCALE en src/tfg/ur5e_constants.py.
ESCALA_BRAZO = np.array([0.2301, 0.1309, 0.2188, 0.2832, 0.3431, 0.4385], dtype=np.float32)

DISTANCIA_MAXIMA = 0.5  # cutoff_distance de la cámara en mjlab
DESTINO = np.array([0.45, 0.10, 0.02], dtype=np.float32)  # respecto a la base del robot
PASO = 0.02  # la red da una orden cada 0.02 s, como al entrenar
PASOS_FISICA = 20  # PASO / max_step_size del SDF (0.02 / 0.001)
PASOS_ESPERA = 150  # 3 s para que el robot llegue a la postura inicial y se quede quieto

# GripperSpeedLimitActionCfg en src/tfg/env_cfgs.py.
PINZA_INICIAL = 0.3
ESCALA_PINZA = 0.5
PINZA_ABIERTA = 0.0
PINZA_CERRADA = 0.8
PASO_MAXIMO_PINZA = 1.41 * PASO  # velocidad de la pinza real

# Medido en MuJoCo: follower = −0.9646 × driver.
RELACION_FOLLOWER = -0.9646
MARGEN_DRIVER = 0.02  # cuánto puede adelantarse el driver al spring_link

CUBO = "model_for_cube_cube"
POSICION_CUBO = [0.45, -0.10, 0.02]  # respecto a la base del robot, apoyado en la mesa
GIRO_CUBO = 30  # grados

# Último dato recibido de Gazebo.
imagen = None
angulos = None
velocidades = None

tiempo_imagen = 0.0
tiempo_articulaciones = 0.0


def colocar_cubo(node):
  pose = Pose()
  pose.name = CUBO
  pose.position.x = POSICION_CUBO[0]
  pose.position.y = POSICION_CUBO[1]
  pose.position.z = POSICION_CUBO[2]
  # Giro alrededor del eje vertical, como cuaternión.
  giro = math.radians(GIRO_CUBO)
  pose.orientation.w = math.cos(giro / 2)
  pose.orientation.z = math.sin(giro / 2)
  hecho, respuesta = node.request("/world/default/set_pose", pose, Pose, Boolean, 1000)
  if not hecho or not respuesta.data:
    raise RuntimeError("Gazebo no ha podido colocar el cubo")


def al_llegar_imagen(msg):
  global imagen, tiempo_imagen
  imagen = np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width)
  tiempo_imagen = msg.header.stamp.sec + msg.header.stamp.nsec / 1e9


def al_llegar_articulaciones(msg):
  global angulos, velocidades, tiempo_articulaciones
  nuevos_angulos = np.zeros(14, dtype=np.float32)
  nuevas_velocidades = np.zeros(14, dtype=np.float32)
  for articulacion in msg.joint:
    if articulacion.name in ARTICULACIONES:
      i = ARTICULACIONES.index(articulacion.name)
      nuevos_angulos[i] = articulacion.axis1.position
      nuevas_velocidades[i] = articulacion.axis1.velocity
  angulos = nuevos_angulos
  velocidades = nuevas_velocidades
  tiempo_articulaciones = msg.header.stamp.sec + msg.header.stamp.nsec / 1e9


def preparar_imagen(imagen):
  """Igual que camera_depth de mjlab: de 0 a 1 y con forma (1, 1, 32, 32)."""
  # Donde no choca con nada, Gazebo da infinito y mjlab da 0.
  imagen = np.nan_to_num(imagen, nan=0.0, posinf=0.0, neginf=0.0)
  imagen = np.clip(imagen, 0.01, DISTANCIA_MAXIMA) / DISTANCIA_MAXIMA
  return imagen.reshape(1, 1, 32, 32).astype(np.float32)


def avanzar(node):
  """Avanza Gazebo 0.02 s y espera a tener los datos de ese instante."""
  tiempo_objetivo = tiempo_articulaciones + PASO

  control = WorldControl()
  control.pause = True
  control.multi_step = PASOS_FISICA
  node.request("/world/default/control", control, WorldControl, Boolean, 1000)

  while tiempo_articulaciones < tiempo_objetivo - 1e-6 or tiempo_imagen < tiempo_objetivo - 1e-6:
    time.sleep(0.001)


def main():
  node = Node()
  node.subscribe(Image, TOPIC_CAMARA, al_llegar_imagen)
  node.subscribe(Model, TOPIC_ARTICULACIONES, al_llegar_articulaciones)

  motores_brazo = []
  for topic in TOPICS_BRAZO:
    motores_brazo.append(node.advertise(topic, Double))

  motor_pinza = node.advertise(TOPIC_PINZA, Double)
  motor_spring_link = node.advertise(TOPIC_SPRING_LINK, Double)
  motor_follower = node.advertise(TOPIC_FOLLOWER, Double)
  motor_coupler = node.advertise(TOPIC_COUPLER, Double)

  red_actor = ort.InferenceSession(RED_ACTOR)
  red_giro = ort.InferenceSession(RED_GIRO)
  ultima_accion = np.zeros(7, dtype=np.float32)

  while imagen is None or angulos is None:
    print("Esperando datos de Gazebo...")
    avanzar(node)

  colocar_cubo(node)
  # Como con el robot real: esperar a que llegue a la postura inicial antes de empezar.
  for i in range(PASOS_ESPERA):
    avanzar(node)
  objetivo_pinza = angulos[10]

  while True:
    camara = preparar_imagen(imagen)
    obs = construir_obs(angulos, velocidades, ultima_accion, DESTINO, camara, red_giro)
    accion = red_actor.run(None, {"obs": obs, "camera": camara})[0][0]
    ultima_accion = accion

    objetivo_brazo = ANGULOS_INICIALES[:6] + ESCALA_BRAZO * accion[:6]
    for i in range(len(TOPICS_BRAZO)):
      motores_brazo[i].publish(Double(data=float(objetivo_brazo[i])))

    pedido = np.clip(PINZA_INICIAL + ESCALA_PINZA * accion[6], PINZA_ABIERTA, PINZA_CERRADA)
    avance = np.clip(pedido - objetivo_pinza, -PASO_MAXIMO_PINZA, PASO_MAXIMO_PINZA)
    objetivo_pinza = objetivo_pinza + avance

    # El driver no puede adelantarse al spring_link (en la pinza real van unidos).
    spring_link = angulos[12]
    driver = min(objetivo_pinza, spring_link + MARGEN_DRIVER)
    motor_pinza.publish(Double(data=float(driver)))

    motor_spring_link.publish(Double(data=float(objetivo_pinza)))
    motor_follower.publish(Double(data=float(RELACION_FOLLOWER * objetivo_pinza)))
    motor_coupler.publish(Double(data=0.0))

    avanzar(node)


if __name__ == "__main__":
  main()
