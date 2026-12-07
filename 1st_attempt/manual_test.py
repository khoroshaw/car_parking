import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from matplotlib.animation import FuncAnimation

from ParkingEnv import ParkingEnv

# ============================================================
# 1. Create your environment
# Replace these values with the parameters you use in your project.
# ============================================================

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

obs, info = env.reset()


# ============================================================
# 2. Set up the figure
# ============================================================

fig, ax = plt.subplots(figsize=(8, 8))

ax.set_xlim(0, env.parkSize)
ax.set_ylim(0, env.parkSize)
ax.set_aspect("equal")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_title("Manual Parking Simulator")

# Parking lot boundary
ax.add_patch(Rectangle((0, 0), env.parkSize, env.parkSize, fill=False, linewidth=2))

# Obstacles
obstacle1 = Polygon(env.fourVertObs1.T, closed=True, color="gray", alpha=0.8)
obstacle2 = Polygon(env.fourVertObs2.T, closed=True, color="gray", alpha=0.8)

ax.add_patch(obstacle1)
ax.add_patch(obstacle2)

# Target parking position
# target_vertices = np.array(
#     [
#         [env.carHeight / 2, env.carWidth / 2],
#         [-env.carHeight / 2, env.carWidth / 2],
#         [-env.carHeight / 2, -env.carWidth / 2],
#         [env.carHeight / 2, -env.carWidth / 2],
#     ]
# ).T

# R = np.array(
#     [
#         [np.cos(env.targetTheta), -np.sin(env.targetTheta)],
#         [np.sin(env.targetTheta), np.cos(env.targetTheta)],
#     ]
# )

# target_vertices1 = R @ target_vertices + env.targetLoc

target = Polygon(
    env.fourVertTarget.T,
    closed=True,
    fill=False,
    edgecolor="orange",
    linewidth=2,
    linestyle="--",
)
ax.add_patch(target)

target_e = Polygon(
    env.fourVertTargetExtended.T,
    closed=True,
    fill=False,
    edgecolor="green",
    linewidth=2,
    linestyle="--",
)
ax.add_patch(target_e)

# Your car
car = Polygon(env.fourVert.T, closed=True, color="royalblue", alpha=0.8)
ax.add_patch(car)

# Heading indicator
(heading_line,) = ax.plot([], [], "r-", linewidth=2)

# Status display
status = ax.text(0.02, 0.98, "", transform=ax.transAxes, verticalalignment="top")

# ============================================================
# 3. Keyboard input
# ============================================================

pressed_keys = set()
traj_return = 0.0


def on_key_press(event):
    global traj_return
    key = event.key.lower() if event.key else ""

    if key == "r":
        global obs, info, done
        seed = np.random.randint(1, 1100)
        obs, info = env.reset(seed=seed)
        traj_return = 0.0
        # 更新状态环境
        obstacle1.set_xy(env.fourVertObs1.T)
        obstacle2.set_xy(env.fourVertObs2.T)
        target.set_xy(env.fourVertTarget.T)
        target_e.set_xy(env.fourVertTargetExtended.T)
        # 更新结束

        pressed_keys.clear()
        done = False
        status.set_text("Reset!")
        return

    pressed_keys.add(key)


def on_key_release(event):
    key = event.key.lower() if event.key else ""
    pressed_keys.discard(key)


fig.canvas.mpl_connect("key_press_event", on_key_press)
fig.canvas.mpl_connect("key_release_event", on_key_release)


# ============================================================
# 4. Convert keyboard input into normalized actions
# ============================================================


def get_manual_action():

    # Calculate the normalized action corresponding to
    # zero physical acceleration and zero steering angular velocity.
    neutral_acc = -(env.accMax + env.accMin) / (env.accMax - env.accMin)

    neutral_omega = -(env.omgMax + env.omgMin) / (env.omgMax - env.omgMin)

    action = np.array([neutral_acc, neutral_omega], dtype=np.float32)

    # up / down: acceleration
    if "up" in pressed_keys:
        action[0] = 1.0
    elif "down" in pressed_keys:
        action[0] = -1.0

    # left / right: steering angular velocity
    if "left" in pressed_keys:
        action[1] = 1.0
    elif "right" in pressed_keys:
        action[1] = -1.0

    return np.clip(action, -1.0, 1.0)


# ============================================================
# 5. Animation update
# ============================================================

done = False


def update(frame):

    global obs, info, done, traj_return

    if not done:

        action = get_manual_action()

        obs, reward, terminated, truncated, info = env.step(action)
        traj_return += reward

        done = terminated or truncated

        if done:
            reward_info_string_done = ""
            for item_name in info:
                reward_info_string_done += item_name + f": {info[item_name]:.2f}\n"
            if terminated:
                status.set_text(
                    f"Episode terminated | Final Return: {traj_return:.2f}\n"
                    + reward_info_string_done
                )
            else:
                status.set_text(
                    f"Time limit reached | Final Return: {traj_return:.2f}\n"
                    + reward_info_string_done
                )

    # Update car geometry
    car.set_xy(env.fourVert.T)

    # Update heading indicator
    center = env.carGeoLoc.flatten()
    front = center + 0.5 * env.carHeight * np.array(
        [np.cos(env.theta), np.sin(env.theta)]
    )

    heading_line.set_data([center[0], front[0]], [center[1], front[1]])

    if not done:
        reward_info_string = ""
        for item_name in info:
            reward_info_string += item_name + f": {info[item_name]:.2f}\n"

        status.set_text(
            f"Seed: {env.np_random_seed}\n"
            f"Velocity: {env.vel:.2f}\n"
            f"Steering angle: {np.rad2deg(env.deltta):.1f} deg\n"
            f"Heading: {np.rad2deg(env.theta):.1f} deg\n"
            f"Old Diff: {env.old_delLocOrd2:.4f}\n"
            f"New Diff: {env.delLocOrd2:.4f}\n"
            f"Reward: {reward:.2f}\n" + reward_info_string
        )

    return car, heading_line, status


# ============================================================
# 6. Run
# ============================================================

ani = FuncAnimation(fig, update, interval=30, blit=False, cache_frame_data=False)

plt.show()
