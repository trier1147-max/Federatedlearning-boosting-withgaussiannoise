from api import PrimalDualFedAlgorithm, FedAlgorithm  # 从api模块导入PrimalDualFedAlgorithm和FedAlgorithm类
from tqdm import trange  # 导入trange函数，用于进度条显示
from collections import namedtuple  # 导入namedtuple，用于创建简单的不可变类
import torch  # 导入PyTorch库，用于深度学习的张量操作

# 定义服务器状态的数据结构，使用namedtuple
ImFL_server_state = namedtuple("ImFL_server_state", ['global_round', 'model', 'lambda_var'])  # 服务器状态包含全局轮次、模型和拉格朗日乘子变量

# 定义不平衡联邦学习算法类，继承自PrimalDualFedAlgorithm
class ImbalanceFL(PrimalDualFedAlgorithm):
    def __init__(self, fed_algorithm: FedAlgorithm, config, logger, auxiliary_data=None):
        # 调用父类的构造函数进行初始化
        super(ImbalanceFL, self).__init__(fed_algorithm, config, logger, auxiliary_data)

    # 服务器初始化函数，初始化服务器状态
    def server_init(self) -> ImFL_server_state:
        model = self.primal_fed_algorithm.server_state.model  # 获取初始模型
        lambda_var = torch.zeros(self.config.n_workers)  # 初始化拉格朗日乘子变量为零向量，大小为客户端数量
        return ImFL_server_state(global_round=0, model=model, lambda_var=lambda_var)

    # 联邦学习步骤函数，执行一轮全局和局部更新
    def step(self):
        sss = self.server_state  # 获取当前服务器状态
        # 计算客户端的权重，考虑到每个客户端的拉格朗日乘子变量
        weights = (1. + sss.lambda_var - torch.mean(sss.lambda_var))  
        client_losses = torch.tensor(self.primal_fed_algorithm.clients_evaluate())  # 计算所有客户端的损失
        self.primal_fed_algorithm.fit(weights, self.config.n_p_steps)  # 使用更新后的权重进行联邦算法的拟合
        model_new = self.primal_fed_algorithm.server_state.model  # 获取更新后的模型
        # 更新拉格朗日乘子变量
        lambda_new = sss.lambda_var + self.config.lambda_lr * (client_losses - torch.mean(client_losses) - self.config.tolerance_epsilon) / self.config.n_workers
        lambda_new = torch.clamp(lambda_new, min=0., max=100.)  # 将拉格朗日乘子变量的值限制在0到100之间
        # 更新服务器状态，增加全局轮次，更新模型和拉格朗日乘子变量
        self.server_state = ImFL_server_state(global_round=sss.global_round+1, model=model_new, lambda_var=lambda_new)

        # print('client_losses', client_losses)  # 打印客户端损失（用于调试）
        # print('weights', weights)  # 打印权重（用于调试）
