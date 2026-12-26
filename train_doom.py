from pathlib import Path

import cv2
import gymnasium as gym
import numpy as np
import vizdoom as vzd
from stable_baselines3 import PPO
from vizdoom import gymnasium_wrapper  # registers VizdoomBasic-v1 with gymnasium

SCENARIO = "VizdoomBasic-v1"
MODEL_OUT = Path(__file__).resolve().parent / "doom_brain"
OBS_SIZE = (84, 84)
TOTAL_STEPS = 40_000
CHECK_EVERY = 10_000
EVAL_ROUNDS = 3


class ResizeScreen(gym.ObservationWrapper):
    def __init__(self, env, size=OBS_SIZE):
        super().__init__(env)
        self.size = size
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(size[1], size[0], 3), dtype=np.uint8
        )

    def observation(self, obs):
        return cv2.resize(obs["screen"], self.size, interpolation=cv2.INTER_AREA)


def make_env(render_mode=None):
    # train at low res for speed; use a bigger window only when watching
    res = (
        vzd.ScreenResolution.RES_640X480
        if render_mode == "human"
        else vzd.ScreenResolution.RES_160X120
    )
    env = gym.make(
        SCENARIO,
        render_mode=render_mode,
        frame_skip=4,
        screen_resolution=res,
    )
    return ResizeScreen(env)


def watch(model, steps_done, rounds=EVAL_ROUNDS):
    print(f"\nPreviewing agent at {steps_done:,} steps...")
    viewer = make_env(render_mode="human")
    try:
        for _ in range(rounds):
            obs, _ = viewer.reset()
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, _ = viewer.step(action)
                done = terminated or truncated
    finally:
        viewer.close()


def main():
    env = make_env()
    model = PPO("CnnPolicy", env, verbose=1, n_steps=1024, batch_size=64)

    try:
        watch(model, 0)

        for steps in range(CHECK_EVERY, TOTAL_STEPS + 1, CHECK_EVERY):
            model.learn(total_timesteps=CHECK_EVERY, reset_num_timesteps=False)
            watch(model, steps)

        model.save(MODEL_OUT)
        print(f"Saved model to {MODEL_OUT.name}.zip")
    except KeyboardInterrupt:
        print("\nTraining stopped early.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
