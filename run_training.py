import torch
import numpy as np
from ParkingEnv import ParkingEnv
from train_ppo import train_ppo
import matplotlib.pyplot as plt

episodes = 2000
state_dim = 16
action_dim = 2
hidden_dim = 128
gamma = 0.9
actor_lr = 1e-4
critic_lr = 5e-3
epochs = 10
labda = 0.9
eps = 0.2
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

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
    gamma=gamma,
)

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

episodes_list = list(range(len(episode_ret_list)))
plt.plot(episodes_list, episode_ret_list)
plt.xlabel("Episodes")
plt.ylabel("Returns")
plt.title("PPO on {}".format(ParkingEnv))
plt.show()
