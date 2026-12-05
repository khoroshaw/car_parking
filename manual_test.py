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
    parkSize=5,
    wheelbase=0.8,
    carWidth=0.5,
    carHeight=1.0,
    velMin=-1,
    velMax=1,
    delMin=-1,
    delMax=1,
    accMin=-1,
    accMax=1,
    omgMin=-1,
    omgMax=1,
    timestep=0.1,
    gamma=0.6,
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
target_vertices = np.array(
    [
        [env.carHeight / 2, env.carWidth / 2],
        [-env.carHeight / 2, env.carWidth / 2],
        [-env.carHeight / 2, -env.carWidth / 2],
        [env.carHeight / 2, -env.carWidth / 2],
    ]
).T

R = np.array(
    [
        [np.cos(env.targetTheta), -np.sin(env.targetTheta)],
        [np.sin(env.targetTheta), np.cos(env.targetTheta)],
    ]
)

target_vertices1 = R @ target_vertices + env.targetLoc

target = Polygon(
    target_vertices1.T,
    closed=True,
    fill=False,
    edgecolor="green",
    linewidth=2,
    linestyle="--",
)
ax.add_patch(target)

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


def on_key_press(event):
    key = event.key.lower() if event.key else ""

    if key == "r":
        global obs, info, done
        seed = np.random.randint(1, 1100)
        obs, info = env.reset(seed=seed)

        # 更新状态环境
        obstacle1.set_xy(env.fourVertObs1.T)
        obstacle2.set_xy(env.fourVertObs2.T)
        R = np.array(
            [
                [np.cos(env.targetTheta), -np.sin(env.targetTheta)],
                [np.sin(env.targetTheta), np.cos(env.targetTheta)],
            ]
        )
        target.set_xy((R @ target_vertices + env.targetLoc).T)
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

    global obs, info, done

    if not done:

        action = get_manual_action()

        obs, reward, terminated, truncated, info = env.step(action)

        done = terminated or truncated

        if done:
            reward_info_string_done = ""
            for item_name in info:
                reward_info_string_done += item_name + f": {info[item_name]:.2f}\n"
            if terminated:
                status.set_text(
                    f"Episode terminated | Reward: {reward:.2f}\n"
                    + reward_info_string_done
                )
            else:
                status.set_text(
                    f"Time limit reached | Reward: {reward:.2f}\n"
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
            f"Reward: {reward:.2f}\n" + reward_info_string
        )

    return car, heading_line, status


# ============================================================
# 6. Run
# ============================================================

ani = FuncAnimation(fig, update, interval=30, blit=False, cache_frame_data=False)

plt.show()
