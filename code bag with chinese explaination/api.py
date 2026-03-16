import torch  # 导入PyTorch库
from tqdm import trange  # 导入tqdm库，用于显示进度条
import ray  # 导入Ray库，用于分布式计算
from utils.general_utils import _evaluate_ray, _evaluate  # 导入通用工具函数，用于模型评估

# 定义一个联邦学习算法的基类
class FedAlgorithm(object):
    def __init__(self,
                 init_model,  # 初始模型
                 client_dataloaders,  # 客户端数据加载器
                 loss,  # 损失函数
                 loggers,  # 日志记录器
                 config,  # 配置参数
                 device  # 计算设备
                 ):
        self.client_dataloaders = client_dataloaders  # 初始化客户端数据加载器
        self.loss = loss  # 初始化损失函数
        self.loggers = loggers  # 初始化日志记录器
        self.config = config  # 初始化配置参数
        self.device = device  # 初始化计算设备
        self.server_state = self.server_init(init_model)  # 初始化服务器状态
        # 初始化客户端状态，每个客户端都有自己的数据加载器
        self.client_states = [self.client_init(self.server_state, client_dataloader) for client_dataloader in
                              self.client_dataloaders]

    # 单步训练，包括客户端更新、模型聚合和模型广播
    def step(self, server_state, client_states, weights):
        # 从所有客户端中随机抽取活动客户端
        active_ids = torch.randperm(self.config.n_workers)[:self.config.n_workers_per_round].tolist()

        # 对活动客户端进行本地训练
        client_states = self.clients_step(client_states, weights, active_ids)

        # 聚合客户端模型更新到服务器模型
        server_state = self.server_step(server_state, client_states, weights, active_ids)

        # 广播更新后的服务器模型到客户端
        client_states = self.clients_update(server_state, client_states, active_ids)

        return server_state, client_states  # 返回更新后的服务器和客户端状态

    # 联邦学习的训练过程
    def fit(self, weights, n_rounds=None):
        if n_rounds is None:  # 如果没有指定轮数，使用配置中的全局轮数
            n_rounds = self.config.n_global_rounds
            _range = trange  # 使用tqdm显示进度条
        else:
            _range = range  # 使用普通的range

        for round in _range(n_rounds):
            self.server_state, self.client_states = self.step(self.server_state, self.client_states, weights)  # 执行训练步骤
            if round % self.config.eval_freq == 0 and self.loggers is not None:  # 每隔一定轮数进行评估
                for logger in self.loggers:
                    logger.log(round, self.server_state.model)  # 记录模型的评估结果

    # 初始化服务器状态，具体实现由子类定义
    def server_init(self, init_model):
        raise NotImplementedError

    # 初始化客户端状态，具体实现由子类定义
    def client_init(self, server_state, client_dataloader):
        raise NotImplementedError

    # 客户端本地训练，具体实现由子类定义
    def clients_step(self, clients_state, weights, active_ids):
        raise NotImplementedError

    # 服务器聚合客户端模型更新，具体实现由子类定义
    def server_step(self, server_state, client_states, weights, active_ids):
        raise NotImplementedError

    # 客户端更新服务器模型，具体实现由子类定义
    def clients_update(self, server_state, clients_state, active_ids):
        raise NotImplementedError

    # 客户端模型评估
    def clients_evaluate(self, active_ids=None):
        if active_ids is None:
            active_ids = list(range(len(self.client_states)))  # 如果未指定活动客户端，使用所有客户端

        active_clients = [self.client_dataloaders[i] for i in active_ids]  # 获取活动客户端的数据加载器
        if self.config.use_ray:
            # 使用Ray进行分布式评估
            clients_loss = ray.get([_evaluate_ray.remote(self.loss, self.device, self.server_state.model, client_dataloader)
                                    for client_dataloader in active_clients])
        else:
            # 使用普通方法进行评估
            clients_loss = [_evaluate(self.loss, self.device, self.server_state.model, client_dataloader)
                            for client_dataloader in active_clients]
        return clients_loss  # 返回评估损失

# 定义一个原始-对偶联邦学习算法类，用于扩展联邦学习算法
class PrimalDualFedAlgorithm(object):
    def __init__(self, primal_fed_algorithm: FedAlgorithm, config, loggers=None, auxiliary_data=None):
        self.config = config  # 初始化配置参数
        self.loggers = loggers  # 初始化日志记录器
        self.primal_fed_algorithm = primal_fed_algorithm  # 原始联邦学习算法
        self.server_state = self.server_init()  # 初始化服务器状态
        self.auxiliary_data = auxiliary_data  # 辅助数据

    # 联邦学习的训练过程
    def fit(self):
        for round in trange(self.config.n_pd_rounds):
            self.step()  # 执行训练步骤
            if self.loggers is not None:
                for logger in self.loggers:
                    logger.log(round * self.config.n_p_steps, self.server_state.model)  # 记录模型的评估结果

    # 单步训练，更新服务器状态，具体实现由子类定义
    def step(self):
        raise NotImplementedError

    # 初始化服务器状态，具体实现由子类定义
    def server_init(self):
        raise NotImplementedError
