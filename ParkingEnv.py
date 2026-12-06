from typing import Optional
import gymnasium as gym
import numpy as np
from shapely.geometry import Polygon


class ParkingEnv(gym.Env):
    def __init__(
        self,
        parkSize,
        wheelbase,
        carWidth,
        carHeight,
        velMin,
        velMax,
        delMin,
        delMax,
        accMin,
        accMax,
        omgMin,
        omgMax,
        timestep,
        gamma,
    ):
        # 环境的相关值
        self.parkSize = parkSize  # 停车场大小
        self.wheelbase = wheelbase  # 车辆轴距
        self.carWidth = carWidth  # 车辆宽度
        self.carHeight = carHeight  # 车辆长度
        # 车头至前轮的距离，也是车位至后轮的距离
        self.carAddLen = (self.carHeight - self.wheelbase) / 2.0
        self.velMin = velMin
        self.velMax = velMax
        self.delMin = delMin
        self.delMax = delMax
        self.accMin = accMin
        self.accMax = accMax
        self.omgMin = omgMin
        self.omgMax = omgMax
        # 时间步
        self.timestep = timestep
        self.stepCnt = 0
        self.gamma = gamma  # 强化学习的衰减因子，与reward有关

        # 进入obs的值或者参与计算的
        self.theta = np.pi / 2  # 车辆航向角，车辆长轴与x轴夹角，[-pi, pi)
        self.thetaPre = np.pi / 2  # 车辆航向角，rew_process_rad
        self.acc = 0.0  # 车辆加速度
        self.vel = 0.0  # 车辆速度
        self.omega = 0.0  # 车辆前轮转向角速度
        self.deltta = 0.0  # 车辆前轮转向角
        self.agentLoc = np.array([-1.0, -1.0], dtype=np.float64).reshape(
            (2, 1)
        )  # [x, y]，车辆“后轴”中心坐标
        self.carGeoLoc = np.array([-1.0, -1.0], dtype=np.float64).reshape(
            (2, 1)
        )  # [x, y]，车辆几何中心坐标
        self.carGeoLocPre = np.array([-1.0, -1.0], dtype=np.float64).reshape(
            (2, 1)
        )  # [x, y]，车辆几何中心坐标，为rew_process_diff所备

        # reset更新值
        self.targetLoc = np.array([-1.0, -1.0], dtype=np.float64).reshape(
            (2, 1)
        )  # [x, y]，目标几何中心坐标
        self.targetTheta = np.pi / 2  # 目标朝向，因倒车入库或侧方停车而异
        self.obs1Loc = np.array([-1.0, -1.0], dtype=np.float64).reshape(
            (2, 1)
        )  # [x, y]，障碍车1几何中心坐标
        self.obs2Loc = np.array([-1.0, -1.0], dtype=np.float64).reshape(
            (2, 1)
        )  # [x, y]，障碍车2几何中心坐标

        # 车辆当前位置与目标位置、车辆当前朝向与目标朝向、障碍物的位置
        self.observation_space = gym.spaces.Dict(
            {
                "locDiff": gym.spaces.Box(
                    low=-np.sqrt(2) * self.parkSize,
                    high=np.sqrt(2) * self.parkSize,
                    shape=(2,),
                    dtype=np.float64,
                ),
                "thetaDiff": gym.spaces.Box(
                    low=-180,
                    high=180,
                    dtype=np.float64,
                ),
                "vel": gym.spaces.Box(
                    low=self.velMin,
                    high=self.velMax,
                    dtype=np.float64,
                ),
                "deltta": gym.spaces.Box(
                    low=self.delMin,
                    high=self.delMax,
                    dtype=np.float64,
                ),
                "parkSize": gym.spaces.Box(
                    low=-self.parkSize,
                    high=self.parkSize,
                    dtype=np.float64,
                ),
                "carSize": gym.spaces.Box(
                    low=-self.carHeight,
                    high=self.carHeight,
                    shape=(3,),
                    dtype=np.float64,
                ),
                "toWall": gym.spaces.Box(
                    low=-np.sqrt(2) * self.parkSize,
                    high=np.sqrt(2) * self.parkSize,
                    shape=(4,),
                    dtype=np.float64,
                ),
                "toObCars": gym.spaces.Box(
                    low=-np.sqrt(2) * self.parkSize,
                    high=np.sqrt(2) * self.parkSize,
                    shape=(2,),
                    dtype=np.float64,
                ),
                "toObCarsDir": gym.spaces.Box(
                    low=-np.sqrt(2) * self.parkSize,
                    high=np.sqrt(2) * self.parkSize,
                    shape=(4,),  # [x1, y1, x2, y2]
                    dtype=np.float64,
                ),
            }
        )
        # 加速度 a 和前轮转向角速度 omega ，都定义为[0, 1]这个范围
        # 后面用上下界放缩
        self.action_space = gym.spaces.Box(
            low=-1,
            high=1,
            shape=(2,),
            dtype=np.float64,
        )  # [a, omega]

    def calcCarWall(self):
        # ChatGPT建议使用ray boundary的算法
        # 每条垂线计算xy分别等于0，parkSize的情况
        x0 = self.carGeoLoc[0]
        y0 = self.carGeoLoc[1]

        # 方向列表
        dir_list = []
        dir_head = np.array(
            [[np.cos(self.theta)], [np.sin(self.theta)]], dtype=np.float64
        )
        dir_tail = -dir_head
        dir_port = np.array(
            [[-np.sin(self.theta)], [np.cos(self.theta)]], dtype=np.float64
        )  # 左舷
        dir_starboard = -dir_port  # 右舷
        dir_list.append(dir_head)
        dir_list.append(dir_tail)
        dir_list.append(dir_port)
        dir_list.append(dir_starboard)

        # 计算车身四个方向到墙壁的有效距离
        ret_list = []
        for car_dir in dir_list:
            # 一共四面墙，每一面都有可能
            wall_dis_list = []
            dis_rightwall = (self.parkSize - x0) / car_dir[0]
            dis_leftwall = -x0 / car_dir[0]
            dis_upwall = (self.parkSize - y0) / car_dir[1]
            dis_downwall = -y0 / car_dir[1]

            # 筛选符合要求的dis
            if (
                (dis_rightwall >= 0)
                and (0 <= y0 + dis_rightwall * car_dir[1])
                and (y0 + dis_rightwall * car_dir[1] <= self.parkSize)
            ):
                wall_dis_list.append(dis_rightwall.item())
            if (
                (dis_leftwall >= 0)
                and (0 <= y0 + dis_leftwall * car_dir[1])
                and (y0 + dis_leftwall * car_dir[1] <= self.parkSize)
            ):
                wall_dis_list.append(dis_leftwall.item())
            if (
                (dis_upwall >= 0)
                and (0 <= x0 + dis_upwall * car_dir[0])
                and (x0 + dis_upwall * car_dir[0] <= self.parkSize)
            ):
                wall_dis_list.append(dis_upwall.item())
            if (
                (dis_downwall >= 0)
                and (0 <= x0 + dis_downwall * car_dir[0])
                and (x0 + dis_downwall * car_dir[0] <= self.parkSize)
            ):
                wall_dis_list.append(dis_downwall.item())

            wall_dis_list.sort()
            if len(wall_dis_list) > 0:
                # 取离障碍物最近的作为障碍距离
                ret_list.append(wall_dis_list[0])
            else:
                ret_list.append(self.parkSize)

        # retDis顺序分别为车前后左右距离墙的距离
        retDis = np.array(ret_list, dtype=np.float64)
        retDis -= np.array(
            [
                self.carHeight / 2,
                self.carHeight / 2,
                self.carWidth / 2,
                self.carWidth / 2,
            ],
            dtype=np.float64,
        )
        return retDis

    def calcVertEdgeDis(self, vert, edgeVert1, edgeVert2):
        vert = vert.squeeze()
        edgeVert1 = edgeVert1.squeeze()
        edgeVert2 = edgeVert2.squeeze()
        ap = vert - edgeVert1
        ab = edgeVert2 - edgeVert1
        dot_prod = ap[0] * ab[0] + ap[1] * ab[1]
        ab_len = np.linalg.norm(ab, ord=2)
        ratio = dot_prod / (ab_len * ab_len)
        ratio_clip = np.clip(ratio, 0, 1)
        rat_ab = ratio_clip * ab
        dis_vec = ap - rat_ab
        return np.linalg.norm(dis_vec, ord=2)

    def calcCarObs(self):
        has_car_collide = self.two_car_collide()
        if has_car_collide:
            return np.array([0, 0], dtype=np.float64)
        else:
            # 利用点积和向量运算计算点到线段距离
            # 主体是计算car到障碍车的距离
            ret_list = []
            for obs_vert in [self.fourVertObs1, self.fourVertObs2]:
                min_dis = self.parkSize
                # 车点到障碍车
                for idx_vert_obs in range(4):
                    vert_obs1 = obs_vert[:, idx_vert_obs].transpose()
                    vert_obs2 = obs_vert[:, (idx_vert_obs + 1) % 4].transpose()
                    for vert_car in self.fourVert.transpose():
                        dis_vert = self.calcVertEdgeDis(vert_car, vert_obs1, vert_obs2)
                        if dis_vert < min_dis:
                            min_dis = dis_vert
                # 障碍车点到车
                for idx_vert_car in range(4):
                    vert_car1 = self.fourVert[:, idx_vert_car].transpose()
                    vert_car2 = self.fourVert[:, (idx_vert_car + 1) % 4].transpose()
                    for vert_obs in obs_vert.transpose():
                        dis_vert = self.calcVertEdgeDis(vert_obs, vert_car1, vert_car2)
                        if dis_vert < min_dis:
                            min_dis = dis_vert
                ret_list.append(min_dis)
            retDis = np.array(ret_list, dtype=np.float64)
            return retDis

    def _get_obs(self):
        # ChatGPT建议用相对坐标，并且全部换成car坐标系的表述！！！
        # 我认为非常有道理
        # obs应属于car坐标系，但是reward的给予应还是世界坐标系

        # ChatGPT建议用sin和cos值代替绝对角度值，因为不连续
        thetaDiff = self.targetTheta - self.theta
        thetaDiffSin = np.sin(thetaDiff)
        thetaDiffCos = np.cos(thetaDiff)

        # 旋转矩阵，转到car坐标系，顺时针地转
        rotMatInv = np.array(
            [
                [np.cos(self.theta), np.sin(self.theta)],
                [-np.sin(self.theta), np.cos(self.theta)],
            ],
            dtype=np.float64,
        )

        # 距目标偏移
        locDiff = self.targetLoc - self.carGeoLoc
        obs1Dir = self.obs1Loc - self.carGeoLoc
        obs2Dir = self.obs2Loc - self.carGeoLoc

        # 旋转，顺时针转
        locDiffRot = np.matmul(rotMatInv, locDiff)
        obs1DirRot = np.matmul(rotMatInv, obs1Dir)
        obs2DirRot = np.matmul(rotMatInv, obs2Dir)
        ObsCarDir = np.vstack([obs1DirRot, obs2DirRot]).reshape(4)

        # 到墙距离
        toWallDis = self.calcCarWall()

        # 到障碍车距离
        toObsCar = self.calcCarObs()

        # # normalize the observation
        # # min-max normalization
        # # \\[ x\_{\text{norm}} = 2\frac{x-x\_{\min}}{x\_{\max}-x\_{\min}}-1 \\]
        # normVel = 2 * (self.vel - self.velMin) / (self.velMax - self.velMin) - 1
        # normDel = 2 * (self.deltta - self.delMin) / (self.delMax - self.delMin) - 1
        # toWallDis = toWallDis / (self.parkSize)
        # toObsCar = toObsCar / (self.parkSize)
        # locDiffRot = locDiffRot / (self.parkSize)
        # ObsCarDir = ObsCarDir / (self.parkSize)

        return {
            "locDiff": locDiffRot.reshape(2),  # (2,)
            "thetaDiff": np.array([np.rad2deg(thetaDiff)]),
            "vel": np.array([self.vel]),
            "deltta": np.array([self.deltta]),
            "parkSize": np.array([self.parkSize]),
            "carSize": np.array([self.carWidth, self.carHeight, self.wheelbase]),
            "toWall": toWallDis,
            "toObCars": toObsCar,
            "toObCarsDir": ObsCarDir,
        }

    def _get_info(self, rew_dict):
        # 目前是返回一个空字典
        if rew_dict is not None:
            return rew_dict
        return {}

    def calc_four_vertices_loc(self):
        """
        思路：
            以后轴中心为原点计算车辆的四个坐标点比较费劲，
            但是，计算车辆的几何中心的坐标点相对容易，
            故可以利用先计算简单的坐标，再利用坐标变换，计算四个点的全局坐标
            而不是盲目地直接计算
            self.theta就是车辆的长轴与x轴的夹角
        """
        # 车辆的初始位置
        pointStack = np.array(
            [
                [self.carHeight / 2, self.carWidth / 2],  # I
                [-self.carHeight / 2, self.carWidth / 2],  # II
                [-self.carHeight / 2, -self.carWidth / 2],  # III
                [self.carHeight / 2, -self.carWidth / 2],  # IV
            ]
        ).transpose()

        # 旋转矩阵
        rotMat = np.array(
            [
                [np.cos(self.theta), -np.sin(self.theta)],
                [np.sin(self.theta), np.cos(self.theta)],
            ],
            dtype=np.float64,
        )

        # 旋转矩阵左乘，得到车辆旋转后的四个点
        self.fourVert = np.matmul(rotMat, pointStack)  # [2, 4]

        # 平移到车辆所在位置
        self.fourVert = self.carGeoLoc + self.fourVert

    def SAT(self, obsFourVert, fourVert):
        # 构建两个矩形可能有的四条法线边
        normalList = []
        normal_1 = fourVert[:, 1] - fourVert[:, 0]
        normal_1 /= np.linalg.norm(normal_1)
        normal_2 = fourVert[:, 2] - fourVert[:, 1]
        normal_2 /= np.linalg.norm(normal_2)
        obs_normal_1 = obsFourVert[:, 1] - obsFourVert[:, 0]
        obs_normal_1 /= np.linalg.norm(obs_normal_1)
        obs_normal_2 = obsFourVert[:, 2] - obsFourVert[:, 1]
        obs_normal_2 /= np.linalg.norm(obs_normal_2)
        normalList.append(normal_1)
        normalList.append(normal_2)
        normalList.append(obs_normal_1)
        normalList.append(obs_normal_2)

        has_collision = True

        # 投影
        for normal in normalList:
            proj_dir = np.array([normal[1], -normal[0]])
            minObs = obsFourVert[0, 0] * proj_dir[0] + obsFourVert[1, 0] * proj_dir[1]
            maxObs = obsFourVert[0, 0] * proj_dir[0] + obsFourVert[1, 0] * proj_dir[1]
            minVert = fourVert[0, 0] * proj_dir[0] + fourVert[1, 0] * proj_dir[1]
            maxVert = fourVert[0, 0] * proj_dir[0] + fourVert[1, 0] * proj_dir[1]
            for vert in obsFourVert.transpose()[1:]:  # 四个点映射到这条法向量上
                vert = vert.squeeze()
                proj_dot_val = vert[0] * proj_dir[0] + vert[1] * proj_dir[1]
                minObs = proj_dot_val if minObs > proj_dot_val else minObs
                maxObs = proj_dot_val if maxObs < proj_dot_val else maxObs
            for vert in fourVert.transpose()[1:]:
                vert = vert.squeeze()
                proj_dot_val = vert[0] * proj_dir[0] + vert[1] * proj_dir[1]
                minVert = proj_dot_val if minVert > proj_dot_val else minVert
                maxVert = proj_dot_val if maxVert < proj_dot_val else maxVert
            if (maxObs < minVert) or (maxVert < minObs):  # 无交集，无碰撞
                has_collision = False
                return has_collision

        return has_collision  # 碰撞情况

    def two_car_collide(self):
        """
        目标：
            判定我们的车和障碍车1与障碍车2是否产生碰撞
            ChatGPT建议使用Separating Axis Theorem (SAT)
            搜索后发现是碰撞检测常用的“分离轴定理”：
            “如果存在一条轴线，两个凸面物体在该轴上的投影没有重叠，那么这两个凸面物体就没有重叠”
        """
        obs1_has_collide = self.SAT(self.fourVertObs1, self.fourVert)
        obs2_has_collide = self.SAT(self.fourVertObs2, self.fourVert)
        return obs1_has_collide or obs2_has_collide

    def wall_collide(self):
        self.calc_four_vertices_loc()
        for vert in self.fourVert.transpose():
            x, y = vert.squeeze()
            # 超出范围，有碰撞
            if (0 >= x) or (x >= self.parkSize) or (0 >= y) or (y >= self.parkSize):
                return True
        return False  # 没碰撞

    def randomCarStart(self):
        findPos = False
        for i in range(1000):  # 总共试1000次
            # 认为老版的太难受了，有些随机是过于随机了
            # self.carGeoLoc[0] = (
            #     self.np_random.random() * (self.parkSize - self.carHeight / 2)
            #     + self.carHeight / 2
            # )
            # self.carGeoLoc[1] = (
            #     self.np_random.random() * (self.parkSize - self.carHeight / 2)
            #     + self.carHeight / 2
            # )
            # self.theta = self.np_random.random() * 2 * np.pi - np.pi

            # 简化版的停车问题
            self.carGeoLoc[0] = (
                self.np_random.random() * (self.parkSize / 3) + self.parkSize / 3
            )
            self.carGeoLoc[1] = 2
            self.theta = (
                self.np_random.random() * np.pi / 3 - np.pi / 6 + self.targetTheta
            )
            self.calc_four_vertices_loc()
            has_car_collide = self.two_car_collide()
            has_wall_collide = self.wall_collide()
            if has_car_collide == False and has_wall_collide == False:
                findPos = True
                break
        # 试了1000次没好结果
        if findPos == False:
            print("Random Initialization of Car Position Failed.")
            self.carGeoLoc[0] = self.parkSize / 2
            self.carGeoLoc[1] = self.parkSize / 2
            self.theta = 7 * np.pi / 18
            self.calc_four_vertices_loc()

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self.stepCnt = 0
        self.acc_list = []
        self.vel_list = []

        # 初始化目标位置及障碍车位置
        # rand_num = self.np_random_seed
        # if rand_num % 2 == 0:  # 倒车入库
        #     # 目标位置与朝向
        #     self.targetLoc = np.array(
        #         [self.parkSize / 2, self.carHeight / 2 + 0.1], dtype=np.float64
        #     ).reshape((2, 1))
        #     self.targetTheta = np.pi / 2

        #     # 障碍车规则的位置，竖着停的
        #     self.obs1Loc = np.array(
        #         [self.parkSize / 2 - self.carWidth, self.carHeight / 2 + 0.1]
        #     ).reshape((2, 1))
        #     self.obs2Loc = np.array(
        #         [self.parkSize / 2 + self.carWidth, self.carHeight / 2 + 0.1]
        #     ).reshape((2, 1))

        #     # 车距拉大一点
        #     self.obs1Loc[0] -= (
        #         self.np_random.random() * self.carWidth / 2 + self.carWidth / 2
        #     )
        #     self.obs2Loc[0] += (
        #         self.np_random.random() * self.carWidth / 2 + self.carWidth / 2
        #     )

        # else:  # 侧方停车
        #     # 目标位置与朝向
        #     self.targetLoc = np.array(
        #         [self.parkSize / 2, self.carWidth / 2 + 0.5], dtype=np.float64
        #     ).reshape((2, 1))
        #     self.targetTheta = 0.0

        #     # 障碍车规则的位置，竖着停的
        #     self.obs1Loc = np.array(
        #         [self.parkSize / 2 - self.carHeight, self.carWidth / 2 + 0.5]
        #     ).reshape((2, 1))
        #     self.obs2Loc = np.array(
        #         [self.parkSize / 2 + self.carHeight, self.carWidth / 2 + 0.5]
        #     ).reshape((2, 1))

        #     # 车距拉大一点
        #     self.obs1Loc[0] -= (
        #         self.np_random.random() * self.carHeight / 2 + self.carHeight / 2
        #     )
        #     self.obs2Loc[0] += (
        #         self.np_random.random() * self.carHeight / 2 + self.carHeight / 2
        #     )

        # 目标位置与朝向，先测试倒车入库--------------------------------------
        self.targetLoc = np.array(
            [self.parkSize / 2, self.carHeight / 2 + 0.1], dtype=np.float64
        ).reshape((2, 1))
        self.targetTheta = np.pi / 2

        # 障碍车规则的位置，竖着停的
        self.obs1Loc = np.array(
            [self.parkSize / 2 - self.carWidth, self.carHeight / 2 + 0.1]
        ).reshape((2, 1))
        self.obs2Loc = np.array(
            [self.parkSize / 2 + self.carWidth, self.carHeight / 2 + 0.1]
        ).reshape((2, 1))
        # 车距拉大些
        self.obs1Loc[0] -= (
            self.np_random.random() * self.carWidth / 2 + self.carWidth / 2
        )
        self.obs2Loc[0] += (
            self.np_random.random() * self.carWidth / 2 + self.carWidth / 2
        )
        # ----------------------------------------------------------------------

        # # 目标位置与朝向，再测试侧方停车---------------------------------------
        # self.targetLoc = np.array(
        #     [self.parkSize / 2, self.carWidth / 2 + 0.5], dtype=np.float64
        # ).reshape((2, 1))
        # self.targetTheta = 0.0

        # # 障碍车规则的位置，竖着停的
        # self.obs1Loc = np.array(
        #     [self.parkSize / 2 - self.carHeight, self.carWidth / 2 + 0.5]
        # ).reshape((2, 1))
        # self.obs2Loc = np.array(
        #     [self.parkSize / 2 + self.carHeight, self.carWidth / 2 + 0.5]
        # ).reshape((2, 1))
        # self.obs1Loc[0] -= self.np_random.random() * self.carHeight
        # self.obs2Loc[0] += self.np_random.random() * self.carHeight
        # # ----------------------------------------------------------------------

        # 构建2辆障碍车和目标位的八个点
        # target
        pointStack0 = np.array(
            [
                [self.carHeight / 2, self.carWidth / 2],  # I
                [-self.carHeight / 2, self.carWidth / 2],  # II
                [-self.carHeight / 2, -self.carWidth / 2],  # III
                [self.carHeight / 2, -self.carWidth / 2],  # IV
            ]
        ).transpose()

        # obs1
        pointStack1 = np.array(
            [
                [self.carHeight / 2, self.carWidth / 2],  # I
                [-self.carHeight / 2, self.carWidth / 2],  # II
                [-self.carHeight / 2, -self.carWidth / 2],  # III
                [self.carHeight / 2, -self.carWidth / 2],  # IV
            ]
        ).transpose()

        # obs2
        pointStack2 = np.array(
            [
                [self.carHeight / 2, self.carWidth / 2],  # I
                [-self.carHeight / 2, self.carWidth / 2],  # II
                [-self.carHeight / 2, -self.carWidth / 2],  # III
                [self.carHeight / 2, -self.carWidth / 2],  # IV
            ]
        ).transpose()

        # 旋转obs1与obs2至基坐标系
        rotMatTarget = np.array(
            [
                [np.cos(self.targetTheta), -np.sin(self.targetTheta)],
                [np.sin(self.targetTheta), np.cos(self.targetTheta)],
            ],
            dtype=np.float64,
        )

        # 计算障碍车的4个点
        self.fourVertTarget = np.matmul(rotMatTarget, pointStack0)
        self.fourVertObs1 = np.matmul(rotMatTarget, pointStack1)
        self.fourVertObs2 = np.matmul(rotMatTarget, pointStack2)

        # 平移obs1和obs2
        self.fourVertTarget = self.targetLoc + self.fourVertTarget
        self.fourVertObs1 = self.obs1Loc + self.fourVertObs1
        self.fourVertObs2 = self.obs2Loc + self.fourVertObs2

        # 宽松一些的区域，只要两辆障碍车之内的区域均可
        self.fourVertTargetExtended = np.hstack(
            [self.fourVertObs1[:, -1:-3:-1], self.fourVertObs2[:, -3::-1]]
        )

        # 初始化车辆位置与朝向
        # ChatGPT提醒了我需要防止初始位置时陷入死循环
        # 因此我固定初始位置，但是随机初始化朝向
        self.randomCarStart()
        self.carGeoLocPre = self.carGeoLoc.copy()
        self.thetaPre = self.theta

        # 计算车辆自己的4个点已经涵盖在randomCarStart中

        # 计算车辆“后轴”中心，后轴中心参与实际的系统计算
        self.agentLoc[0] = self.carGeoLoc[0] - 0.5 * self.wheelbase * np.cos(self.theta)
        self.agentLoc[1] = self.carGeoLoc[1] - 0.5 * self.wheelbase * np.sin(self.theta)

        self.vel = 0.0
        self.deltta = 0.0
        obs = self._get_obs()
        info = self._get_info(None)
        return obs, info

    def step(self, action):
        self.stepCnt += 1
        # 时间截断
        truncated = self.stepCnt >= 1000

        # 运动学模型，瞬时值
        # 会通过算法保证其是在各自范围中，范围均为[-1, 1]
        # 理想情况下，min与max都是绝对值相同的
        # min-max normalization
        self.acc = (action[0] + 1) * (self.accMax - self.accMin) / 2 + self.accMin
        self.omega = (action[1] + 1) * (self.omgMax - self.omgMin) / 2 + self.omgMin

        # 运动学模型，叠加值
        self.vel += self.acc * self.timestep
        self.deltta += self.omega * self.timestep
        # 限额
        self.vel = np.clip(self.vel, self.velMin, self.velMax)
        self.deltta = np.clip(self.deltta, self.delMin, self.delMax)

        # 这里认为航向角先变化，后轴坐标再变化
        self.thetaPre = self.theta
        self.theta += self.vel / self.wheelbase * np.tan(self.deltta) * self.timestep
        # 限额
        self.theta = (self.theta + np.pi) % (2 * np.pi) - np.pi

        # 后轴坐标更新
        self.agentLoc[0] += self.vel * np.cos(self.theta) * self.timestep
        self.agentLoc[1] += self.vel * np.sin(self.theta) * self.timestep

        # 计算几何中心和四个点
        self.carGeoLocPre = self.carGeoLoc.copy()
        self.carGeoLoc[0] = self.agentLoc[0] + 0.5 * self.wheelbase * np.cos(self.theta)
        self.carGeoLoc[1] = self.agentLoc[1] + 0.5 * self.wheelbase * np.sin(self.theta)
        self.calc_four_vertices_loc()

        # 观测值
        observation = self._get_obs()

        # 终止条件，3个：撞车；撞墙；到达合法位置
        has_car_collide = self.two_car_collide()
        has_wall_collide = self.wall_collide()
        # ChatGPT建议重写到达合法位置
        delTheta = self.targetTheta - self.theta
        sinDelTheta = np.sin(delTheta)
        cosDelTheta = np.cos(delTheta)

        # delTheta == 0时，delThetaAtan2 == 0
        delThetaAtan2 = np.atan2(sinDelTheta, cosDelTheta)
        delLocOrd2 = np.linalg.norm(x=self.targetLoc - self.carGeoLoc, ord=2)

        # 奖励函数的借用到这里来
        carRect = Polygon(self.fourVert.T)
        targetRect = Polygon(self.fourVertTarget.T)
        targetRectExtended = Polygon(self.fourVertTargetExtended.T)

        parking_complete = (
            True
            if (
                (np.abs(delThetaAtan2) <= (np.deg2rad(20)))
                and (
                    carRect.intersection(targetRectExtended).area
                    >= 0.8 * self.carWidth * self.carHeight
                )  # 原本(delLocOrd2 <= 0.1)，放宽松些，x，y均在一定范围内即可
                and (np.abs(self.vel) < 0.03)  # 停车时车速要小
            )
            else False
        )
        terminated = has_wall_collide or has_car_collide or parking_complete

        # 奖励函数
        rew_dict = {}
        # 首先需要让车子往目标方向开，这一点很重要
        # 之前设计的奖励函数都没有鼓励车子往目标方向开，不知道为什么
        # 首先应该鼓励车子往下开
        rew_loc = -2 * delLocOrd2
        rew_dict["rew_loc"] = rew_loc

        what_matters_coef = np.exp(-delLocOrd2 / self.carHeight)
        # 鼓励car向目标位置移动
        # 还是需要过程值
        old_delLocOrd2 = np.linalg.norm(x=self.targetLoc - self.carGeoLocPre, ord=2)
        rew_process_loc = 100 if old_delLocOrd2 > delLocOrd2 else 0
        process_loc_coef = (
            np.inner(
                (self.targetLoc - self.carGeoLocPre).T,
                (self.carGeoLoc - self.carGeoLocPre).T,
            )
            / (old_delLocOrd2 * old_delLocOrd2)
        ).item()
        rew_process_loc = process_loc_coef * rew_process_loc
        self.old_delLocOrd2 = old_delLocOrd2
        self.delLocOrd2 = delLocOrd2
        rew_dict["rew_process_loc"] = rew_process_loc

        # 把朝向也做成过程值
        old_delTheta = self.targetTheta - self.thetaPre
        old_sinDelTheta = np.sin(old_delTheta)
        old_cosDelTheta = np.cos(old_delTheta)
        old_delThetaAtan2 = np.atan2(old_sinDelTheta, old_cosDelTheta)

        rew_process_rad = (
            10
            * what_matters_coef
            * (
                np.rad2deg(np.abs(old_delThetaAtan2))
                - np.rad2deg(np.abs(delThetaAtan2))
            )
        )
        rew_dict["rew_process_rad"] = rew_process_rad

        # ChatGPT建议，对于停车也有个reward
        rew_vel_parking = -20 * what_matters_coef * self.vel * self.vel
        rew_dict["rew_vel_parking"] = rew_vel_parking

        # ChatGPT建议，对于障碍物的距离都增加reward
        # 也就是墙壁和障碍车
        # 取距离car最近的障碍物
        safe_distance = 0.1
        # 到墙距离
        to_wall = self.calcCarWall()
        # 到障碍车距离
        to_obs_car = self.calcCarObs()
        obs_dis_array = np.hstack([to_wall, to_obs_car])
        rew_obstacle = (
            -10 * (safe_distance - np.min(obs_dis_array).item())
            if np.min(obs_dis_array).item() < safe_distance
            else 0.0
        )
        rew_dict["rew_obstacle"] = rew_obstacle

        # 碰撞与成功
        rew_collision = -100 if (has_car_collide or has_wall_collide) else 0
        rew_success = 1000 if parking_complete else 0
        rew_time_limit = -500 if truncated else 0
        rew_dict["rew_collision"] = rew_collision
        rew_dict["rew_success"] = rew_success
        rew_dict["rew_time_limit"] = rew_time_limit

        # car与target区域如果相交，那么鼓励更多的相交
        # 把二者相交的面积（或者与之正比的值）表达出来即可
        # 感觉又可以用到SAT，需要改造一下
        rew_intersect = 2 * carRect.intersection(targetRectExtended).area
        rew_intersect += 20 * carRect.intersection(targetRect).area
        rew_dict["rew_intersect"] = rew_intersect

        # 鼓励快速完成任务，每一步都加一个-1
        rew_time = -1
        rew_dict["rew_time"] = rew_time

        # 惩罚待着不动
        self.acc_list.append(action[0])
        self.vel_list.append(self.vel)
        rew_lazy_penalty = (
            (
                -10
                if (
                    np.abs(np.mean(self.acc_list[-10:])) < 0.01
                    and np.abs(np.mean(self.vel_list[-10:])) < 0.01
                )
                else 0
            )
            if len(self.acc_list) >= 10
            else 0
        )
        rew_dict["rew_lazy_penalty"] = rew_lazy_penalty

        # 为了停车惩罚过快
        rew_fast_penalty = -2.5 * (action[0] * action[0] + action[1] * action[1])
        rew_dict["rew_fast_penalty"] = rew_fast_penalty

        # 总体奖励函数
        reward = (
            rew_loc
            + rew_process_loc
            + rew_process_rad
            + rew_vel_parking
            + rew_obstacle
            + rew_collision
            + rew_success
            + rew_time_limit
            + rew_intersect
            + rew_time
            + rew_lazy_penalty
            + rew_fast_penalty
        )

        # 额外信息，用于debug等
        info = self._get_info(rew_dict)

        return observation, reward, terminated, truncated, info
