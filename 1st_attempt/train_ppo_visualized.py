import numpy as np
from tqdm import tqdm
from PPO import PPO
from datetime import datetime
import os
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle


def train_ppo_viz(
    env,
    episodes,
    state_dim,
    action_dim,
    hidden_dim,
    gamma,
    actor_lr,
    critic_lr,
    epochs,
    labda,  # for advantage
    eps,  # for PPO-clipping
    device,
    visualize=False,
):
    algo = PPO(
        state_dim,
        action_dim,
        hidden_dim,
        gamma,
        actor_lr,
        critic_lr,
        epochs,
        labda,  # for advantage
        eps,  # for PPO-clipping
        device,
    )

    if os.listdir("./1st_attempt/checkpoints"):
        algo.load_model("./1st_attempt/checkpoints/checkpoint_latest.pt")

    state, info = env.reset()

    # ------------------------------------------------------------
    # Optional visualization (same layout and plot text as manual_test)
    # ------------------------------------------------------------
    if visualize:
        plt.ion()

        fig, ax = plt.subplots(figsize=(8, 8))
        ax.set_xlim(0, env.parkSize)
        ax.set_ylim(0, env.parkSize)
        ax.set_aspect("equal")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_title("PPO Training Simulator")

        # Parking lot boundary
        ax.add_patch(
            Rectangle((0, 0), env.parkSize, env.parkSize, fill=False, linewidth=2)
        )

        # Obstacles
        obstacle1 = Polygon(env.fourVertObs1.T, closed=True, color="gray", alpha=0.8)
        obstacle2 = Polygon(env.fourVertObs2.T, closed=True, color="gray", alpha=0.8)
        ax.add_patch(obstacle1)
        ax.add_patch(obstacle2)

        # Target parking position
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

        def update_target():
            target.set_xy(env.fourVertTarget.T)
            target_e.set_xy(env.fourVertTargetExtended.T)

        # Your car
        car = Polygon(env.fourVert.T, closed=True, color="royalblue", alpha=0.8)
        ax.add_patch(car)

        # Heading indicator
        (heading_line,) = ax.plot([], [], "r-", linewidth=2)

        # Status display
        status = ax.text(
            0.02, 0.98, "", transform=ax.transAxes, verticalalignment="top"
        )

        plt.show(block=False)

    # PPO是on-policy算法
    episode_ret_list = []
    for i in range(10):
        with tqdm(total=int(episodes / 10), desc=f"Iteration {i+1}") as pbar:
            for j in range(int(episodes / 10)):
                state, info = env.reset()
                done = False
                traj_dict = {
                    "states": [],
                    "states_dict": [],
                    "actions": [],
                    "rewards": [],
                    "next_states": [],
                    "next_states_dict": [],
                    "dones": [],
                }
                episode_ret = 0.0
                traj_dict["states_dict"].append(state)

                # ParkingEnv的state是一个dict，需要先转换成torch能接受的np.array
                state_list = [state[item_name] for item_name in state]
                state = np.hstack(state_list)  # (16,)

                # for reward design, which i dread
                info_list = []

                if visualize:
                    if not plt.fignum_exists(fig.number):
                        visualize = False
                    else:
                        # The environment may generate a new layout on reset.
                        obstacle1.set_xy(env.fourVertObs1.T)
                        obstacle2.set_xy(env.fourVertObs2.T)
                        update_target()
                        car.set_xy(env.fourVert.T)
                        heading_line.set_data([], [])
                        status.set_text(
                            f"Episode: {len(episode_ret_list) + 1}\n"
                            f"Seed: {env.np_random_seed}\n"
                            "Starting episode..."
                        )
                        fig.canvas.draw_idle()
                        plt.pause(0.001)

                while not done:
                    # 这里只当作单维度的np.array输给env
                    action, action_tanh = algo.take_action(state)
                    action_tanh_array = action_tanh.squeeze().numpy().astype(np.float64)
                    next_state, reward, terminated, truncated, info = env.step(
                        action_tanh_array
                    )
                    traj_dict["states_dict"].append(next_state)  # 快一拍，无所谓
                    traj_dict["next_states_dict"].append(next_state)
                    done = terminated or truncated

                    # 与state同理，要改next_state为np.array
                    next_state_list = [
                        next_state[item_name] for item_name in next_state
                    ]
                    next_state = np.hstack(next_state_list)  # (16,)
                    traj_dict["states"].append(state)  # np.array
                    traj_dict["actions"].append(action)  # torch.tensor
                    traj_dict["rewards"].append(reward)  # float
                    traj_dict["next_states"].append(next_state)  # np.array
                    traj_dict["dones"].append(done)  # boolean
                    state = next_state
                    episode_ret += reward

                    if visualize:
                        if not plt.fignum_exists(fig.number):
                            visualize = False
                        else:
                            # Update car geometry
                            car.set_xy(env.fourVert.T)

                            # Update heading indicator
                            center = env.carGeoLoc.flatten()
                            front = center + 0.5 * env.carHeight * np.array(
                                [np.cos(env.theta), np.sin(env.theta)]
                            )
                            heading_line.set_data(
                                [center[0], front[0]],
                                [center[1], front[1]],
                            )

                            reward_info_string = ""
                            for item_name in info:
                                reward_info_string += (
                                    f"{item_name}: {info[item_name]:.2f}\n"
                                )

                            status.set_text(
                                f"Seed: {env.np_random_seed}\n"
                                f"Velocity: {env.vel:.2f}\n"
                                f"Steps: {env.stepCnt}\n"
                                f"Steering angle: "
                                f"{np.rad2deg(env.deltta):.1f} deg\n"
                                f"Heading: {np.rad2deg(env.theta):.1f} deg\n"
                                f"Reward: {reward:.2f}\n"
                                f"Episode return: {episode_ret:.2f}\n"
                                + reward_info_string
                            )

                            if done:
                                end_reason = (
                                    "Episode terminated"
                                    if terminated
                                    else "Time limit reached"
                                )
                                status.set_text(
                                    f"{end_reason}\n"
                                    f"Final Return: {episode_ret:.2f}\n"
                                    + reward_info_string
                                )

                            fig.canvas.draw_idle()
                            plt.pause(0.001)

                    # for reward
                    # info_list.append(info)

                algo.update(traj_dict)
                episode_ret_list.append(episode_ret)

                # for reward
                # with open("info.txt", "a") as f:
                #     for item in info_list:
                #         f.write(f"{item}\n")
                #     f.write("anthor trajectory: \n")

                if (j + 1) % 10 == 0:
                    pbar.set_postfix(
                        {
                            "episode": f"{j + 1 + i * (episodes / 10)}",
                            "last_10_episodes_return_avg": (
                                f"{np.mean(episode_ret_list[-10:]):.3f}"
                            ),
                        }
                    )
                pbar.update(1)

    # save model
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    algo.save_model(f"./1st_attempt/checkpoints/checkpoint_{timestamp}.pt")
    algo.save_model("./1st_attempt/checkpoints/checkpoint_latest.pt")

    if visualize and plt.fignum_exists(fig.number):
        status.set_text("Training finished")
        plt.ioff()
        plt.show()

    return episode_ret_list
