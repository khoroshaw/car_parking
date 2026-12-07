import torch
import numpy as np
from ParkingEnv import ParkingEnv
from train_ppo import train_ppo
from train_ppo_visualized import train_ppo_viz
import matplotlib.pyplot as plt

gamma = 0.99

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
    gamma=gamma,
)

obs, _ = env.reset()
state_dim = len(np.concatenate([v.flatten() for v in obs.values()]))
action_dim = env.action_space.shape[0]
episodes = 1000
hidden_dim = 512

actor_lr = 1e-4
critic_lr = 5e-3
epochs = 10
labda = 0.9
eps = 0.2
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


episode_ret_list = train_ppo(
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
)

# episode_ret_list = train_ppo_viz(
#     env,
#     episodes,
#     state_dim,
#     action_dim,
#     hidden_dim,
#     gamma,
#     actor_lr,
#     critic_lr,
#     epochs,
#     labda,  # for advantage
#     eps,  # for PPO-clipping
#     device,
#     visualize=True,
# )

episodes_list = list(range(len(episode_ret_list)))
plt.plot(episodes_list, episode_ret_list)
plt.xlabel("Episodes")
plt.ylabel("Returns")
plt.title("PPO on {}".format(ParkingEnv))
plt.show()
