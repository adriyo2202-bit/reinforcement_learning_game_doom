from pathlib import Path

import cv2
import gymnasium as gym
import vizdoom as vzd
from stable_baselines3 import PPO
from vizdoom import gymnasium_wrapper  # registers VizdoomBasic-v1 with gymnasium

BASE_DIR = Path(__file__).resolve().parent
SCENARIO = "VizdoomBasic-v1"
MODEL_PATH = BASE_DIR / "doom_brain"
VIDEO_PATH = BASE_DIR / "doom_ai_demo.mp4"
WINDOW_NAME = "Doom AI Demo"
OBS_SIZE = (84, 84)


def draw_hud(frame, title, stats, accent):
    out = frame.copy()
    cv2.rectangle(out, (0, 0), (640, 62), (18, 18, 18), -1)
    cv2.putText(out, title, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.70, accent, 2, cv2.LINE_AA)
    cv2.putText(out, stats, (14, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.rectangle(out, (0, 446), (640, 480), (18, 18, 18), -1)
    cv2.putText(
        out,
        "Keys: [T] Trained AI   [R] Random   [Q] Quit & Save MP4",
        (14, 469),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )
    return out


def main():
    model_file = MODEL_PATH.with_suffix(".zip")
    if not model_file.exists():
        print(f"Model not found ({model_file.name}). Run train_doom.py first.")
        return

    model = PPO.load(MODEL_PATH)
    env = gym.make(
        SCENARIO,
        render_mode=None,
        frame_skip=4,
        screen_resolution=vzd.ScreenResolution.RES_640X480,
    )

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(VIDEO_PATH), fourcc, 12.0, (640, 480))
    recording = writer.isOpened()
    if not recording:
        print(f"Warning: couldn't open video writer for {VIDEO_PATH.name}, playback only.")

    mode = "random"
    round_num = 0
    hits = 0
    running = True

    try:
        while running:
            round_num += 1
            obs, _ = env.reset()
            done = False
            score = 0.0
            last_frame = obs["screen"]
            display = None
            switched = False

            while not done and running:
                frame = obs["screen"]
                last_frame = frame
                small = cv2.resize(frame, OBS_SIZE, interpolation=cv2.INTER_AREA)

                if mode == "trained":
                    action, _ = model.predict(small, deterministic=True)
                    move = int(action)
                    title = "AFTER TRAINING: PPO Agent"
                    accent = (80, 230, 120)
                else:
                    move = int(env.action_space.sample())
                    title = "BEFORE TRAINING: Random Actions"
                    accent = (75, 95, 255)

                obs, reward, terminated, truncated, _ = env.step(move)
                score += float(reward)
                done = terminated or truncated

                if not done:
                    last_frame = obs["screen"]
                elif score > 0:
                    hits += 1

                bgr = cv2.cvtColor(last_frame, cv2.COLOR_RGB2BGR)
                stats = f"Round {round_num}  |  Score: {score:+.0f}  |  Targets Hit: {hits}"
                display = draw_hud(bgr, title, stats, accent)

                if recording:
                    writer.write(display)
                cv2.imshow(WINDOW_NAME, display)

                # ~80 ms delay keeps the playback watchable at ~12 fps
                key = cv2.waitKey(80) & 0xFF
                if key in (ord("q"), ord("Q")):
                    running = False
                elif key in (ord("t"), ord("T")):
                    mode = "trained"
                    round_num = 0
                    hits = 0
                    switched = True
                    break
                elif key in (ord("r"), ord("R")):
                    mode = "random"
                    round_num = 0
                    hits = 0
                    switched = True
                    break

            if running and not switched and display is not None:
                # hold the last frame briefly between rounds
                for _ in range(7):
                    if recording:
                        writer.write(display)
                    cv2.imshow(WINDOW_NAME, display)
                    if (cv2.waitKey(80) & 0xFF) in (ord("q"), ord("Q")):
                        running = False
                        break

                if mode == "random" and round_num >= 3:
                    mode = "trained"
                    round_num = 0
                    hits = 0
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        writer.release()
        env.close()
        cv2.destroyAllWindows()

    if recording:
        print(f"Saved video: {VIDEO_PATH.name}")


if __name__ == "__main__":
    main()
