from gymnasium.utils.env_checker import check_env
from ParkingEnv import ParkingEnv
import numpy as np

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

check_env(env)

obs, info = env.reset()
print(obs)
# {'locDiff': array([-0.21755583, -0.40591047]),
# 'thetaDiffSin': array([-0.72871139]),
# 'thetaDiffCos': array([0.68482094]),
# 'vel': array([0.]), 'deltta': array([0.]),
# 'toWall': array([0.15507056, 0.23119101, 0.20489631, 0.6512789 ]),
# 'toObCars': array([0.32541631, 0.48281324]),
# 'toObCarsDir': array([-0.33812855, -0.27761021, -0.04088113, -0.59390834])}
print(type(obs))
# <class 'dict'>
obs_list = [obs[item_name] for item_name in obs]
print(obs_list)
# [array([-0.21755583, -0.40591047]),
# array([-0.72871139]),
# array([0.68482094]),
# array([0.]),
# array([0.]),
# array([0.15507056, 0.23119101, 0.20489631, 0.6512789 ]),
# array([0.32541631, 0.48281324]),
# array([-0.33812855, -0.27761021, -0.04088113, -0.59390834])]
obs_array = np.hstack(obs_list)
print(obs_array)
# [-0.21755583 -0.40591047 -0.72871139  0.68482094  0.          0.
#  0.15507056  0.23119101  0.20489631  0.6512789   0.32541631  0.48281324
# -0.33812855 -0.27761021 -0.04088113 -0.59390834]
print(obs_array.shape)
# (16,)


act = np.random.random((2))
print(type(act))
# <class 'numpy.ndarray'>
print(act.shape)
# (2,)
observation, reward, terminated, truncated, info = env.step(act)
print(observation)
# {'locDiff': array([-0.21758041, -0.40590815]),
# 'thetaDiffSin': array([-0.72872126]),
# 'thetaDiffCos': array([0.68481043]),
# 'vel': array([0.00132453]),
# 'deltta': array([0.08682135]),
# 'toWall': array([0.15504801, 0.2312135 , 0.20487925, 0.65125281]),
# 'toObCars': array([0.32543019, 0.48281314]),
# 'toObCarsDir': array([-0.33815128, -0.27760615, -0.04090842, -0.59390856])}
print(reward)
# -0.05451949347662837
print(terminated)
# False
print(truncated)
# False
print(info)
# {'rew_process_diff': np.float64(-0.006765471373526566),
# 'rew_process_rad': np.float64(-5.551231713486395e-05),
# 'rew_collision': 0,
# 'rew_success': 0,
# 'rew_time': -0.01,
# 'rew_action_clip': np.float64(-0.03769850978596694)}
