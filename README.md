<<<<<<< HEAD
# Doom AI (PPO + ViZDoom)

A small reinforcement learning project where a PPO agent learns to play Doom's `VizdoomBasic-v1` scenario straight from screen pixels. Built with `vizdoom`, `gymnasium`, `stable-baselines3`, and OpenCV.

## What's inside

- `train_doom.py` — trains a `CnnPolicy` PPO agent for 40,000 steps and opens a live preview every 10,000 steps so you can watch it improve.
- `show_demo.py` — side-by-side comparison viewer that runs a random agent first, then switches to the trained model (and records `doom_ai_demo.mp4`).
- `doom_brain.zip` — pretrained model weights so you can try the demo right away without retraining.
- `doom_ai_demo.mp4` — sample recorded run from `show_demo.py`.
- `requirements.txt` — Python dependencies.

## How to clone and use

### 1. Clone the repo

Replace `<your-username>/<your-repo>` with your GitHub repo URL:

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
```

### 2. Set up a virtual environment

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Watch the demo

```bash
python show_demo.py
```

It starts with 3 rounds of random actions, then switches to the trained agent automatically. It also writes the session to `doom_ai_demo.mp4`.

Controls inside the viewer window:
- `T` — switch to the trained AI
- `R` — switch back to random actions
- `Q` — quit and finish saving the video

### 5. Train your own model

```bash
python train_doom.py
```

By default this runs for 40,000 timesteps total, pauses every 10,000 steps to pop open a preview window for 3 rounds, and saves the result to `doom_brain.zip`.

## How it works

- Environment: `VizdoomBasic-v1` with `frame_skip=4`.
- Input preprocessing: frames are resized to `84x84` RGB using `cv2.INTER_AREA` before going into the CNN.
- Algorithm: `PPO("CnnPolicy")` with `n_steps=1024` and `batch_size=64`.
- Training uses `160x120` headless frames for speed; previews and demos render at `640x480`.

## Notes

- Running ViZDoom generates a local `_vizdoom.ini` file with your system paths. It is listed in `.gitignore` so it won't be committed.
- If OpenCV can't open a window on a headless machine, training still works, just remove the `watch(...)` calls in `train_doom.py`.
- To train longer, change `TOTAL_STEPS` at the top of `train_doom.py`.
=======
# reinforcement_learning_game_doom
>>>>>>> f856defae725c04072c84901a4876dcd570dbff5
