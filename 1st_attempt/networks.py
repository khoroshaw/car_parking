import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class PolicyNet(nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim):
        super(PolicyNet, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)

        self.fc_mean = nn.Linear(hidden_dim, action_dim)

        # 多元高斯分布，要求协方差矩阵PositiveDefinite()
        # 所以fc_cov还不能随便生成nxn个数字
        # 对于我们这个2-dim的action space，实际上可以假设是个对称正定矩阵
        # 这里采用Cholesky分解，我只需要fc_cov输出3个值即可
        self.action_dim = action_dim
        self.cholesky_dim = action_dim * (action_dim + 1) // 2
        # self.fc_cov_chol = nn.Linear(hidden_dim, self.cholesky_dim)
        self.fc_cov_ind = nn.Linear(hidden_dim, self.action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))

        mean = F.tanh(self.fc_mean(x))

        # # 由chol构建cov
        # # 为保证正定性，对L的对角线做softplus操作
        # chol = F.softplus(self.fc_cov_chol(x)) + 1e-6
        # L = torch.zeros(
        #     *chol.shape[:-1],
        #     self.action_dim,
        #     self.action_dim,
        #     dtype=chol.dtype,
        #     device=chol.device
        # )
        # L_xy_idx = torch.tril_indices(
        #     self.action_dim, self.action_dim, device=chol.device
        # )
        # L[..., L_xy_idx[0], L_xy_idx[1]] = chol

        # # 计算最后的协方差矩阵
        # cov = L @ L.transpose(-1, -2)
        # return mean, cov

        # 改成独立多元高斯分布
        cov_ind = F.softplus(self.fc_cov_ind(x)) + 1e-6
        return mean, cov_ind


class PolicyNetCrossAtt(nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim):
        super(PolicyNetCrossAtt, self).__init__()
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.action_dim = action_dim
        self.cholesky_dim = action_dim * (action_dim + 1) // 2
        # 按照目前的obs的呈现方式，可以尝试：
        # x[...,0:3]可以放一组，作为与目标值的差距
        # x[...,3:5]可以放一组，作为当前的运动状态值
        # x[...,5:]可以放一组，car的物理结构值以及与障碍物相关的值
        self.fc1_to_target = nn.Linear(3, hidden_dim)
        self.fc1_moving = nn.Linear(2, hidden_dim)
        self.fc2_moving = nn.Linear(2, hidden_dim)
        self.fc1_collision = nn.Linear(14, hidden_dim)
        self.fc2_collision = nn.Linear(14, hidden_dim)
        # 你说要不要玩个cross-att，同志？
        # 如果真要玩的话，我认为是moving和collision为to_target提供信息
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)

        self.fc_mean = nn.Linear(hidden_dim, action_dim)

        # 多元高斯分布，要求协方差矩阵PositiveDefinite()
        # 所以fc_cov还不能随便生成nxn个数字
        # 对于我们这个2-dim的action space，实际上可以假设是个对称正定矩阵
        # 这里采用Cholesky分解，我只需要fc_cov输出3个值即可
        # self.fc_cov_chol = nn.Linear(hidden_dim, self.cholesky_dim)
        self.fc_cov_ind = nn.Linear(hidden_dim, self.action_dim)

    def cross_attention(self, q, k, v):
        att = q @ k.T / np.sqrt(self.hidden_dim).item()
        att_sm = F.softmax(att, dim=-1)
        return att_sm @ v

    def forward(self, x):
        # 按照目前的obs的呈现方式，可以尝试：
        # x[...,0:3]可以放一组，作为与目标值的差距
        # x[...,3:5]可以放一组，作为当前的运动状态值
        # x[...,5:]可以放一组，car的物理结构值以及与障碍物相关的值
        x_t = F.relu(self.fc1_to_target(x[..., 0:3]))
        x_m_k = F.relu(self.fc1_moving(x[..., 3:5]))
        x_m_v = F.relu(self.fc2_moving(x[..., 3:5]))
        x_c_k = F.relu(self.fc1_collision(x[..., 5:]))
        x_c_v = F.relu(self.fc2_collision(x[..., 5:]))
        y = self.cross_attention(x_t, x_m_k, x_m_v)
        y = self.cross_attention(y, x_c_k, x_c_v)

        y = F.relu(self.fc2(y))
        y = F.relu(self.fc3(y))

        mean = F.tanh(self.fc_mean(y))

        # # 由chol构建cov
        # # 为保证正定性，对L的对角线做softplus操作
        # chol = F.softplus(self.fc_cov_chol(x)) + 1e-6
        # L = torch.zeros(
        #     *chol.shape[:-1],
        #     self.action_dim,
        #     self.action_dim,
        #     dtype=chol.dtype,
        #     device=chol.device
        # )
        # L_xy_idx = torch.tril_indices(
        #     self.action_dim, self.action_dim, device=chol.device
        # )
        # L[..., L_xy_idx[0], L_xy_idx[1]] = chol

        # # 计算最后的协方差矩阵
        # cov = L @ L.transpose(-1, -2)
        # return mean, cov

        # 改成独立多元高斯分布
        cov_ind = F.softplus(self.fc_cov_ind(y)) + 1e-6
        return mean, cov_ind


# PPO使用的是价值函数V，而非动作价值函数Q
class ValueNet(nn.Module):
    def __init__(self, state_dim, hidden_dim):
        super(ValueNet, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x
