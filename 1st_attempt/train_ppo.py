import numpy as np
from tqdm import tqdm
from PPO import PPO
from datetime import datetime
import os


def train_ppo(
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
                            "last_10_episodes_return_avg": f"{np.mean(episode_ret_list[-10:]):.3f}",
                        }
                    )
                pbar.update(1)

    # save model
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    algo.save_model(f"./1st_attempt/checkpoints/checkpoint_{timestamp}.pt")
    algo.save_model("./1st_attempt/checkpoints/checkpoint_latest.pt")
    return episode_ret_list
