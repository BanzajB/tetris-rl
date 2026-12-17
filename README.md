# Tetris agent with PPO (Stable-Baselines3) and a custom Gymnasium environment

A reinforcement learning agent that learns to play Tetris **from raw pixels**.
The game runs as a separate Java server; a custom Gymnasium environment communicates with it over TCP,
and a PPO agent with a CNN policy is trained on several environments in parallel.

![Best evaluation episode](assets/replay.gif)

## Highlights

- **Custom Gymnasium environment** wrapping an external game process: binary TCP protocol, PNG frame decoding, grayscale 84×84 observations. It passes the SB3 `check_env` validation.
- **Reward shaping** based on game-state deltas (cleared lines, holes, stack height, step and game-over penalties) to deal with sparse rewards.
- **PPO + CnnPolicy** (Stable-Baselines3, PyTorch) on 4 parallel environments (`make_vec_env`, `VecTransposeImage`).
- Training logged with `Monitor` (learning curves), plus evaluation and a GIF of the best episode.

## Approach

| Component | Choice |
|---|---|
| Observation | grayscale frame, 84×84×1 |
| Actions | move left / right, rotate CCW / CW, hard drop (5 discrete) |
| Reward | +10·Δlines − 0.5·Δholes − 0.1·Δheight − 0.01 per step − 5 on game over |
| Algorithm | PPO, `CnnPolicy` |
| Hyperparameters | n_steps 512, batch 256, lr 2.5e-4, ent_coef 0.01, γ 0.99 |
| Training | 500k timesteps, 4 envs, ~1 h 45 min on a Kaggle GPU (~80 FPS) |

## Results (reference run, 500k timesteps)

![Learning curves](assets/learning_curve.png)

| Metric | Start of training | End of training |
|---|---|---|
| Mean episode length (steps) | 45 | ~214 |
| Mean episode reward (shaped) | −26.4 | −28.6 |

Best evaluation episode (1,000 steps × 4 envs, deterministic policy): **160 steps survived, 0 lines cleared**, return −20.6.

**What this means:** the agent learned to survive almost 5× longer than at the start,
but within 500k steps it did not learn to clear lines. The shaped reward stayed roughly flat,
so the penalties for holes and height dominate the signal. This is a known difficulty of pixel-based Tetris
and motivates the next steps below.

> **Improved run:** _TODO: fill in after the next training run (timesteps, mean lines per episode, best episode)._

## Next steps

- Train longer (2–5M steps) with more parallel environments.
- Feature-based observation (column heights, holes, bumpiness) with an MLP policy.
- Action space over final placements (column × rotation) instead of single moves.
- Add a bumpiness penalty and a per-piece bonus; compare PPO with DQN and a heuristic baseline.

## How to run

Requirements: Python 3.10+, **Java 11+**, a GPU recommended.

```bash
pip install -r requirements.txt
```

1. Download `TetrisTCPserver_v0.6.jar` from [JavaTetris4RL](https://github.com/aiotlab-teaching/JavaTetris4RL).
2. Point the notebook to it: `export TETRIS_JAR=/path/to/TetrisTCPserver_v0.6.jar` (or edit `JAR_PATH` in the notebook).
3. Run `tetris_ppo.ipynb` top to bottom. The notebook starts the server, trains the agent, saves the model
   (`tetris_ppo_cnn_4env_500k.zip`), the learning curves and the GIF to `assets/`.

On Kaggle: upload the JAR as a dataset and set `TETRIS_JAR` to its path under `/kaggle/input/...`.

## Project structure

```
├── tetris_ppo.ipynb     # environment, training, evaluation
├── assets/              # learning curves and GIF used in this README
├── requirements.txt
└── README.md
```

## Acknowledgements

The Tetris TCP server comes from [aiotlab-teaching/JavaTetris4RL](https://github.com/aiotlab-teaching/JavaTetris4RL).
The project started as a course assignment (Deep Learning applications course on Kaggle).
