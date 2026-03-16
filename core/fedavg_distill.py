from api import FedAlgorithm  # 从api模块导入联邦算法的基类FedAlgorithm
import ray  # 导入Ray库，用于分布式计算
from collections import namedtuple  # 导入namedtuple，用于创建简单的不可变类
from utils.model_utils import FunctionEnsemble  # 导入FunctionEnsemble类，用于处理模型的集合操作
import torch  # 导入PyTorch库，用于深度学习中的张量操作
from torch.optim import SGD  # 从PyTorch的优化器模块导入随机梯度下降(SGD)优化器
import copy  # 导入copy模块，用于深拷贝Python对象
from core.ffgb_distill import kl_oracle, oracle_config, l2_oracle, new_dataloader_from_target, oracle_from_dataloader
# 从core.ffgb_distill模块导入知识蒸馏相关的函数和配置

# 定义服务器和客户端状态的数据结构，使用namedtuple
FEDAVG_D_server_state = namedtuple("FEDAVG_D_server_state", ['global_round', 'model'])  # 服务器状态包含全局轮次和模型
FEDAVG_D_client_state = namedtuple("FEDAVG_D_client_state", ['global_round', 'model'])  # 客户端状态包含全局轮次和模型

# 定义联邦平均算法的蒸馏版本类，继承自FedAlgorithm
class FEDAVG_D(FedAlgorithm):
    def __init__(self, init_model, make_model, client_dataloaders, distill_dataloader, Dx_loss, loggers, config, device):
        # 调用父类的构造函数进行初始化
        super(FEDAVG_D, self).__init__(init_model, client_dataloaders, None, loggers, config, device)
        self.distill_dataloader = distill_dataloader  # 蒸馏数据加载器，用于知识蒸馏
        self.make_model = make_model  # 用于创建新模型的函数
        if self.config.use_ray:
            ray.init()  # 如果配置中启用了Ray，则初始化Ray

    # 服务器初始化函数，初始化服务器状态
    def server_init(self, init_model):
        return FEDAVG_D_server_state(global_round=1, model=init_model)

    # 客户端初始化函数，初始化客户端状态
    def client_init(self, server_state, client_dataloader):
        return FEDAVG_D_client_state(global_round=server_state.global_round, model=server_state.model)

    # 客户端执行步骤函数，对活跃的客户端进行本地训练
    def clients_step(self, clients_state, weights, active_ids):
        # 选出活跃的客户端及其对应的数据加载器
        active_clients = zip([clients_state[i] for i in active_ids], [self.client_dataloaders[i] for i in active_ids])
        # 如果未使用Ray，则在本地逐个对客户端进行训练
        if not self.config.use_ray:
            new_clients_state = [client_step(self.config, client_state, client_dataloader, self.device)
                                 for client_state, client_dataloader in active_clients]
        else:
            # 如果使用了Ray，则进行分布式训练
            new_clients_state = ray.get(
                [ray_dispatch.remote(self.config, client_state, client_dataloader, self.device)
                for client_state, client_dataloader in active_clients])
        # 更新每个客户端的状态
        for i, new_client_state in zip(active_ids, new_clients_state):
            clients_state[i] = new_client_state
        return clients_state

    # 服务器执行步骤函数，聚合客户端模型更新
    def server_step(self, server_state, client_states, weights, active_ids):
        active_clients = [client_states[i] for i in active_ids]  # 选出活跃的客户端状态
        new_model = server_state.model  # 初始化新模型为服务器当前模型
        f = FunctionEnsemble()  # 创建一个模型集合对象，用于知识蒸馏

        # 添加每个客户端的模型到模型集合中，均匀加权
        for client_state in active_clients:
            f.add_function(client_state.model, 1./len(active_ids))

        # 配置蒸馏过程的参数
        distill_config = oracle_config(
            epoch=self.config.distill_oracle_epoch,
            weight_decay=self.config.distill_oracle_weight_decay,
            lr=self.config.distill_oracle_lr
        )

        # 根据数据集类型选择合适的蒸馏方法
        if 'emnist-digit' == self.config.dataset_distill or 'emnist-letter' == self.config.dataset_distill:
            # 为知识蒸馏创建一个新的数据加载器，避免重复计算目标函数
            print('create a new dataloader for efficient knowledge distillation')
            target = f  # 目标为模型集合f
            distill_dataloader = new_dataloader_from_target(target, self.distill_dataloader, self.device)
            # 使用新的数据加载器生成新模型
            new_model = oracle_from_dataloader(distill_config, new_model, distill_dataloader, self.device)
        else:
            # 根据配置选择不同的蒸馏方法
            if self.config.distill_oracle == "kl":
                oracle = kl_oracle  # Kullback-Leibler散度蒸馏
                target = f  # 目标为模型集合f
            elif self.config.distill_oracle == "l2":
                oracle = l2_oracle  # L2范数蒸馏
                target = lambda data, label: f(data)  # 使用f的输出作为目标
            else:
                return NotImplementedError  # 如果配置不匹配，返回未实现错误
            new_model = oracle(distill_config, target, new_model, self.distill_dataloader, self.device)

        # 更新服务器状态，增加全局轮次并更新模型
        new_server_state = FEDAVG_D_server_state(
            global_round=server_state.global_round + 1,
            model=new_model
        )
        return new_server_state

    # 客户端更新函数，用于更新客户端状态
    def clients_update(self, server_state, clients_state, active_ids):
        return [FEDAVG_D_client_state(global_round=server_state.global_round, model=server_state.model) for client_state in clients_state]

# Ray远程函数，用于并行化客户端训练步骤
@ray.remote(num_gpus=.25)
def ray_dispatch(config, client_state: FEDAVG_D_client_state, client_dataloader, device):
    return client_step(config, client_state, client_dataloader, device)

# 客户端训练步骤函数，在本地数据集上训练模型
def client_step(config, client_state: FEDAVG_D_client_state, client_dataloader, device):
    f_local = copy.deepcopy(client_state.model)  # 深拷贝客户端模型，创建本地模型
    f_local.requires_grad_(True)  # 允许计算梯度

    optimizer = SGD(f_local.parameters(), lr=config.fedavg_d_local_lr, weight_decay=config.fedavg_d_weight_decay)  # 初始化随机梯度下降优化器
    loss_fn = torch.nn.CrossEntropyLoss()  # 定义交叉熵损失函数

    # 本地训练循环
    for epoch in range(config.fedavg_d_local_epoch):
        for data, label in client_dataloader:
            optimizer.zero_grad()  # 梯度归零
            data = data.to(device)
            label = label.to(device)
            loss = loss_fn(f_local(data), label)  # 计算损失
            loss.backward()  # 反向传播计算梯度
            torch.nn.utils.clip_grad_norm_(parameters=f_local.parameters(), max_norm=5)  # 梯度裁剪，防止梯度爆炸
            optimizer.step()  # 更新模型参数

    f_local.requires_grad_(False)  # 训练完成后禁用梯度计算

    # 返回更新后的客户端状态
    return FEDAVG_D_client_state(global_round=client_state.global_round, model=f_local)
