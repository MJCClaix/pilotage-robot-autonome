import json
import threading
import time

import cv2
import mujoco.viewer
import softcam
from pydantic.dataclasses import dataclass
from screeninfo import screeninfo

from simulator.paths import (
    robot_specs_file_path,
    robot_urdf_path,
    scene_parameters_file_path,
    textures_folder_path,
)
from simulator.robots.robot_2026.robot2026 import Robot2026
from simulator.scenes.scene_model import SceneModel
from simulator.specs.robot_specs import RobotSpecs
from simulator.specs.scene_parameters import SceneParameters

# Résolution et fréquence de la caméra virtuelle softcam (Full HD)
CAMERA_WIDTH = 1920
CAMERA_HEIGHT = 1080
CAMERA_FPS = 30
# Fréquence de rafraîchissement de la fenêtre 3D (au-delà, aucun gain visuel)
VIEWER_FPS = 60


@dataclass
class SimulatorResources:
    robot_specs: RobotSpecs
    scene_parameters: SceneParameters


def load_resources() -> SimulatorResources:
    with open(robot_specs_file_path) as f:
        robot_specs = RobotSpecs(**json.load(f))

    with open(scene_parameters_file_path) as f:
        scene_parameters = SceneParameters(**json.load(f))

    return SimulatorResources(robot_specs=robot_specs, scene_parameters=scene_parameters)


def configure_camera_renderer(sim_spec: mujoco.MjSpec) -> tuple[int, int]:
    """ Configure le rendu de la caméra du robot en Full HD, dimensions attendues par la caméra virtuelle"""
    sim_spec.visual.global_.offwidth = CAMERA_WIDTH
    sim_spec.visual.global_.offheight = CAMERA_HEIGHT

    return CAMERA_WIDTH, CAMERA_HEIGHT


def configure_collisions(model: mujoco.MjModel):
    """ Déplace les collisions du robot vers le groupe 3"""
    for geom_id in range(model.ngeom):
        body_name = mujoco.mj_id2name(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            model.geom_bodyid[geom_id]
        )

        if body_name and body_name.startswith("robot/") and model.geom_group[geom_id] == 0:
            model.geom_group[geom_id] = 3


def build_simulator_model(simulator_resources: SimulatorResources) -> tuple[mujoco.MjSpec, mujoco.MjModel, mujoco.MjData]:
    sim_spec = mujoco.MjSpec()

    configure_camera_renderer(sim_spec)

    scene = SceneModel(sim_spec, simulator_resources.scene_parameters, textures_folder_path)
    robot = Robot2026(robot_urdf_path, simulator_resources.robot_specs)

    scene.add_robot(robot)

    sim_model, sim_data = scene.compile()

    return sim_spec, sim_model, sim_data


def camera_loop(sim_model: mujoco.MjModel, sim_data: mujoco.MjData, lock: threading.Lock, stop_event: threading.Event) -> None:
    """Rend la caméra du robot à CAMERA_FPS dans un thread dédié et envoie les images à softcam

    Le renderer et la caméra softcam sont créés et utilisés uniquement dans ce thread (contexte OpenGL lié au thread).
    L'état physique est copié sous verrou, puis le rendu se fait hors verrou pour ne pas bloquer la physique.
    """
    sim_camera_width = screeninfo.get_monitors()[0].width
    sim_camera_height = round(CAMERA_HEIGHT * sim_camera_width / CAMERA_WIDTH)
    renderer = mujoco.Renderer(sim_model, height=sim_camera_height, width=sim_camera_width)
    camera = softcam.camera(CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS)
    period = 1 / CAMERA_FPS
    snapshot = mujoco.MjData(sim_model)

    try:
        while not stop_event.is_set():
            frame_start = time.perf_counter()

            with lock:
                mujoco.mj_copyData(snapshot, sim_model, sim_data)

            renderer.update_scene(snapshot, camera="camera")
            image = renderer.render()

            # softcam attend une image BGR de la taille exacte de la caméra
            image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            image_bgr_resized = cv2.resize(image_bgr, (CAMERA_WIDTH, CAMERA_HEIGHT))
            camera.send_frame(image_bgr_resized)

            # Attente jusqu'à la prochaine image, interrompue immédiatement si on demande l'arrêt
            remaining = period - (time.perf_counter() - frame_start)
            if remaining > 0:
                stop_event.wait(remaining)

    finally:
        renderer.close()
        camera.delete()


def main():
    simulator_resources = load_resources()

    sim_spec, sim_model, sim_data = build_simulator_model(simulator_resources)

    configure_collisions(sim_model)

    lock = threading.Lock()
    stop_event = threading.Event()
    camera_thread = threading.Thread(
        target=camera_loop,
        args=(sim_model, sim_data, lock, stop_event),
        daemon=True,
    )

    viewer_period = 1 / VIEWER_FPS
    last_sync = 0.0

    try:
        with mujoco.viewer.launch_passive(sim_model, sim_data) as viewer:
            camera_thread.start()
            start_time = time.time()

            while viewer.is_running():

                step_start = time.time()

                with lock:
                    if start_time + 2 < time.time():
                        sim_data.ctrl[0] = -0.5
                        sim_data.ctrl[1] = 0.5
                        sim_data.ctrl[2] = 0.5
                        sim_data.ctrl[3] = -0.5

                    # Simulation physique
                    mujoco.mj_step(sim_model, sim_data)

                # Synchronisation du viewer 3D, limitée à VIEWER_FPS
                if step_start - last_sync >= viewer_period:
                    viewer.sync()
                    last_sync = step_start

                # Gestion du temps de simulation
                dt = sim_model.opt.timestep - (time.time() - step_start)
                if dt > 0:
                    time.sleep(dt)

    finally:
        stop_event.set()
        if camera_thread.is_alive():
            camera_thread.join()

if __name__ == "__main__":
    main()
