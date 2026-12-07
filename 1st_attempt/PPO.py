import numpy as np
import torch
import torch.nn.functional as F
from networks import PolicyNet, ValueNet

# from ParkingEnv import ParkingEnv
# import gymnasium as gym


class PPO:
    def __init__(
        self,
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
        self.actor = PolicyNet(state_dim, hidden_dim, action_dim).to(device)
        self.critic = ValueNet(state_dim, hidden_dim).to(device)
        self.actor_optim = torch.optim.Adam(params=self.actor.parameters(), lr=actor_lr)
        self.critic_optim = torch.optim.Adam(
            params=self.critic.parameters(), lr=critic_lr
        )
        self.gamma = gamma
        self.epochs = epochs
        self.labda = labda
        self.eps = eps
        self.device = device

    def take_action(self, state):
        # ParkingEnv中的state是一个dict，在train_ppo中将其转换成了np.array
        # 维度为(state_dim, )
        state_array = np.array([state])  # 转成(1, state_dim)
        state_tensor = torch.tensor(state_array, dtype=torch.float).to(self.device)
        mean, cov = self.actor(state_tensor)

        # # 多元高斯分布
        # dist = torch.distributions.MultivariateNormal(
        #     loc=mean,
        #     covariance_matrix=cov.reshape(
        #         -1, self.actor.action_dim, self.actor.action_dim
        #     ),
        # )

        # 换成独立高斯分布
        dist = torch.distributions.Normal(loc=mean, scale=cov)

        # action要在[-1, 1]范围内，采用Tanh-Squashed Gaussian
        action = dist.sample()
        action_tanh = F.tanh(action)

        # print("Mean:", mean.detach().cpu().numpy())
        # print("Covariance:", cov.detach().cpu().numpy())
        # print("Raw action:", action.detach().cpu().numpy())
        # print("Tanh action:", action_tanh.detach().cpu().numpy())
        # print("-" * 15)

        return action, action_tanh  # same shape

    def update(self, traj_dict):
        # trajectory的相关值
        # states, next_states，按照torch的说法先转成np.array更快些
        states = torch.tensor(np.array(traj_dict["states"]), dtype=torch.float).to(
            self.device
        )
        # traj_dict["actions"]每一项是二维torch.tensor，直接转换报错
        # actions = torch.tensor(traj_dict["actions"], dtype=torch.float).to(self.device)
        actions = torch.hstack(traj_dict["actions"]).reshape(-1, 2).to(self.device)
        rewards = (
            torch.tensor(traj_dict["rewards"], dtype=torch.float)
            .view(-1, 1)  # 防出现(x, )的情况
            .to(self.device)
        )
        next_states = torch.tensor(
            np.array(traj_dict["next_states"]), dtype=torch.float
        ).to(torch.float)
        dones = (
            torch.tensor(traj_dict["dones"], dtype=torch.float)
            .view(-1, 1)
            .to(self.device)
        )

        # 计算PPO相关内容
        ## 计算时序差分
        td_targets = rewards + self.gamma * self.critic(next_states) * (1 - dones)
        td_errors = td_targets - self.critic(states)
        ## 计算advantage
        # 使用广义优势估计，GAE
        # GAE的每一项，都是本时间步t的td_error，加上后续至∞的时间步的td_error的(λγ)^t倍
        td_errors = td_errors.detach().cpu().numpy()
        advantage = 0.0
        advantage_list = []
        for td_error in reversed(td_errors):
            advantage = self.labda * self.gamma * advantage + td_error
            advantage_list.append(advantage)
        advantage_list.reverse()
        advantage_tensor = torch.tensor(np.array(advantage_list), dtype=torch.float).to(
            self.device
        )

        ## 计算老action分布
        # means, covs = self.actor(states)
        # covs = covs.reshape(-1, self.actor.action_dim, self.actor.action_dim)

        # # 多元高斯分布
        # old_action_dists = torch.distributions.MultivariateNormal(
        #     loc=means.detach(), covariance_matrix=covs.detach()
        # )
        # # 采用多维高斯分布
        # old_log_probs = old_action_dists.log_prob(actions)

        # 换成独立高斯分布
        means, covs = self.actor(states)
        # 也需要detach，否则twice报错
        old_action_dists = torch.distributions.Normal(
            loc=means.detach(), scale=covs.detach()
        )
        # log prob，求和相当于prob相乘，独立高斯分布的联合概率如此求
        old_log_probs = old_action_dists.log_prob(actions).sum(dim=-1)

        # epoch training，一条轨迹更新epochs次actor和critic
        # 在PPO的前身TRPO中，其大方向是为了保证Value函数的期望值在每次迭代中的升高，来实现策略的“提升”
        # TRPO的实现方式是，最大化advantage期望
        # PPO通过“裁剪”和“近端更新”的机制，强行保证了新旧策略的差异不会太大
        # 由于策略更新，导致需要解决state和action两个变量的分布变化的问题
        # action变化这里采用了重要性采样，所以需要new - old
        # state变化其实是做了近似，认为old state和new state没有大变化，采用old state分布计算
        # 所以可以用上面这个old_log_probs
        for i in range(self.epochs):
            # torch.autograd.set_detect_anomaly(True, check_nan=False)

            # # 多元高斯分布
            # mus, stdMats = self.actor(states)  # 为了和之前的变量做区分
            # # mu和stdMat是更新过后的actor得到state-action分布，new prob
            # new_action_dists = torch.distributions.MultivariateNormal(
            #     mus, stdMats.reshape(-1, self.actor.action_dim, self.actor.action_dim)
            # )
            # new_log_probs = new_action_dists.log_prob(actions)

            # 换成独立高斯分布
            mus, stdMats = self.actor(states)
            new_action_dists = torch.distributions.Normal(mus, stdMats)
            new_log_probs = new_action_dists.log_prob(actions).sum(dim=-1)

            ppo_ratio = torch.exp(new_log_probs - old_log_probs)
            # advantage是old prob计算得到的
            surrogate_obj1 = ppo_ratio * advantage_tensor
            surrogate_obj2 = (
                torch.clamp(ppo_ratio, 1 - self.eps, 1 + self.eps) * advantage_tensor
            )
            # 求old prob下的期望（就是求均值）
            actor_loss = torch.mean(-torch.min(surrogate_obj1, surrogate_obj2))
            # 求old prob下的期望（就是求均值），td_targets也是old prob留下的
            # td_targets这里是目标值，需要detach，否则going back twice报错
            critic_loss = torch.mean(
                F.mse_loss(self.critic(states), td_targets.detach())
            )
            self.actor_optim.zero_grad()
            self.critic_optim.zero_grad()
            actor_loss.backward()
            critic_loss.backward()
            self.actor_optim.step()
            self.critic_optim.step()

    def save_model(self, path):
        checkpoint = {
            "actor_state_dict": self.actor.state_dict(),
            "critic_state_dict": self.critic.state_dict(),
            "actor_optim_state_dict": self.actor_optim.state_dict(),
            "critic_optim_state_dict": self.critic_optim.state_dict(),
        }
        torch.save(checkpoint, path)

    def load_model(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)

        self.actor.load_state_dict(checkpoint["actor_state_dict"])
        self.critic.load_state_dict(checkpoint["critic_state_dict"])

        self.actor_optim.load_state_dict(checkpoint["actor_optim_state_dict"])
        self.critic_optim.load_state_dict(checkpoint["critic_optim_state_dict"])


# algo = PPO(3, 2, 5, 0.5, 0.6, 0.6, 10, 0.4, 0.6, torch.device("cpu"))
# state_list = []
# for i in range(4):
#     state_list.append(np.random.random(3))
# print(state_list)
# # [array([0.63237344, 0.14901969, 0.74056119]),
# # array([0.71550504, 0.87723176, 0.54628147]),
# # array([0.1810156 , 0.35980583, 0.5649799 ]),
# # array([0.69047624, 0.59868509, 0.35801875])]
# action, action_tanh = algo.take_action(np.array(state_list))
# print(action)
# # tensor([[-0.0990, -0.0311],
# #         [ 0.9911,  0.2815],
# #         [ 1.3684,  0.5616],
# #         [ 0.2640, -0.7142]])
# print(action.shape)
# # torch.Size([4, 2])，其中4是我state_list的长度


# state = np.random.random(3)
# print(state.shape)
# # (3,)
# action, action_tanh = algo.take_action(state)
# print(action)
# # tensor([[-0.3071,  1.1291]])
# print(action.shape)
# # torch.Size([1, 2])
# print(action_tanh)
# print(action_tanh.shape)

# state_array = np.array([state])
# print(state_array.shape)
# # (1, 3)
# action, action_tanh = algo.take_action(state_array)
# print(action)
# # tensor([[ 0.1259, -1.1474]])
# print(action.shape)
# # torch.Size([1, 2])
