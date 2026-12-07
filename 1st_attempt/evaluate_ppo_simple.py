import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

from ParkingEnv import ParkingEnv
from networks import PolicyNet

# ========================= Configuration =========================

env = ParkingEnv(
    parkSize=3,
    wheelbase=0.8,
    carWidth=0.5,
    carHeight=1.0,
    velMin=-0.5,
    velMax=0.5,
    delMin=-np.pi / 6,
    delMax=np.pi / 6,
    accMin=-0.3,
    accMax=0.3,
    omgMin=-np.pi / 12,
    omgMax=np.pi / 12,
    timestep=0.1,
    gamma=0.99,
)

MODEL_PATH = (
    "./1st_attempt/checkpoints/checkpoint_latest.pt"  # Change to your saved model path
)
HIDDEN_DIM = 512  # Must match the value used during training
NUM_EPISODES = 20
MAX_STEPS = 1000
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ========================= Load trained PPO actor =========================

obs, _ = env.reset()
state_dim = len(np.concatenate([v.flatten() for v in obs.values()]))
action_dim = env.action_space.shape[0]

actor = PolicyNet(state_dim, HIDDEN_DIM, action_dim).to(DEVICE)

checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
actor.load_state_dict(checkpoint["actor_state_dict"])
actor.eval()


# ========================= Visualization =========================

fig, ax = plt.subplots(figsize=(7, 7))
ax.set_xlim(0, env.parkSize)
ax.set_ylim(0, env.parkSize)
ax.set_aspect("equal")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.grid(True)

target_patch = Polygon(
    np.zeros((4, 2)), closed=True, color="green", alpha=0.3, label="Target"
)
obs1_patch = Polygon(np.zeros((4, 2)), closed=True, color="gray", label="Obstacle cars")
obs2_patch = Polygon(np.zeros((4, 2)), closed=True, color="gray")
car_patch = Polygon(
    np.zeros((4, 2)), closed=True, color="royalblue", label="Controlled car"
)

ax.add_patch(target_patch)
ax.add_patch(obs1_patch)
ax.add_patch(obs2_patch)
ax.add_patch(car_patch)
# Heading indicator
(heading_line,) = ax.plot([], [], "r-", linewidth=2)

status_text = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top")
ax.legend(loc="lower right")


def update_visualization(episode, step, episode_return, action, reward, info):
    # Target parking space
    local_vertices = np.array(
        [
            [env.carHeight / 2, env.carWidth / 2],
            [-env.carHeight / 2, env.carWidth / 2],
            [-env.carHeight / 2, -env.carWidth / 2],
            [env.carHeight / 2, -env.carWidth / 2],
        ]
    )
    rotation = np.array(
        [
            [np.cos(env.targetTheta), -np.sin(env.targetTheta)],
            [np.sin(env.targetTheta), np.cos(env.targetTheta)],
        ]
    )
    target_vertices = local_vertices @ rotation.T + env.targetLoc.reshape(1, 2)

    target_patch.set_xy(target_vertices)
    obs1_patch.set_xy(env.fourVertObs1.T)
    obs2_patch.set_xy(env.fourVertObs2.T)
    car_patch.set_xy(env.fourVert.T)

    # Update heading indicator
    center = env.carGeoLoc.flatten()
    front = center + 0.5 * env.carHeight * np.array(
        [np.cos(env.theta), np.sin(env.theta)]
    )

    heading_line.set_data([center[0], front[0]], [center[1], front[1]])

    reward_info_string = ""
    for item_name in info:
        reward_info_string += item_name + f": {info[item_name]:.2f}\n"

    status_text.set_text(
        f"Episode: {episode}\n"
        f"Step: {step}\n"
        f"Return: {episode_return:.2f}\n"
        f"Velocity: {env.vel:.2f}\n"
        f"Action: [{action[0]:.2f}, {action[1]:.2f}]\n"
        f"Reward: {reward:.2f}\n" + reward_info_string
    )

    fig.canvas.draw_idle()
    plt.pause(0.001)


# ========================= Evaluate PPO =========================

episode_returns = []
success_count = 0

plt.ion()

for episode in range(1, NUM_EPISODES + 1):
    np_seed = np.random.randint(1, 1000)
    obs, _ = env.reset(seed=np_seed)
    episode_return = 0.0

    for step in range(1, MAX_STEPS + 1):

        # Convert observation dictionary into a 1D tensor
        state = np.concatenate([v.flatten() for v in obs.values()])
        state = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(DEVICE)

        # Deterministic action: use the mean of the policy distribution
        with torch.no_grad():
            mean, _ = actor(state)
            action = torch.tanh(mean).squeeze(0).cpu().numpy()

        obs, reward, terminated, truncated, info = env.step(action)
        episode_return += reward

        update_visualization(episode, step, episode_return, action, reward, info)

        if terminated or truncated:
            break

    success = info.get("rew_success", 0) > 0
    success_count += int(success)
    episode_returns.append(episode_return)

    if success:
        result = "Success"
    elif info.get("rew_collision", 0) < 0:
        result = "Collision"
    else:
        result = "Truncated / time limit"

    print(
        f"Episode {episode}: "
        f"Return = {episode_return:.2f}, "
        f"Steps = {step}, "
        f"Result = {result}"
    )

print("\nEvaluation finished.")
print(f"Average return: {np.mean(episode_returns):.2f}")
print(f"Success rate: {success_count}/{NUM_EPISODES}")

env.close()
plt.ioff()
plt.show()
