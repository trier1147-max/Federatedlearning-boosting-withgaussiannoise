import argparse  # 导入 argparse 库，用于解析命令行参数

def make_parser():
    parser = argparse.ArgumentParser()  # 创建一个 ArgumentParser 对象

    # 一般配置
    parser.add_argument('--n_pd_rounds', type=int, default=5000, help='PDFL 的总对偶轮次')  # 对偶联邦学习的总轮次
    parser.add_argument('--n_global_rounds', type=int, default=5000, help='FL 的总通信轮次')  # 联邦学习的总通信轮次
    parser.add_argument('--test_batch_size', type=int, default=200)  # 测试批量大小
    parser.add_argument('--use_ray', action='store_true')  # 是否使用 Ray 进行分布式计算
    parser.add_argument('--load_model', action='store_true')  # 是否加载已有的模型
    parser.add_argument('--device', type=str, default='cuda')  # 设备类型（如 CPU 或 CUDA）
    parser.add_argument('--test_metric', type=str, choices=['accuracy', 'class_wise_accuracy'],
                        default='class_wise_accuracy', help='TensorBoard 中要报告的指标')  # 测试指标类型
    parser.add_argument('--eval_freq', type=int, default=1, help='测试损失的检查频率')  # 评估频率
    parser.add_argument('--weighted', action='store_true', help='允许客户端初始权重不同')  # 是否使用加权
    parser.add_argument('--loss_fn', type=str, choices=['focal-loss', 'cross-entropy-loss'],
                        default='cross-entropy-loss', help='损失函数类型')  # 损失函数类型

    # 神经网络训练的技巧
    parser.add_argument('--no_data_augmentation', action='store_true', help='禁用数据增强')  # 是否禁用数据增强
    parser.add_argument('--use_gradient_clip', action='store_true')  # 是否使用梯度剪裁
    parser.add_argument('--gradient_clip_constant', type=float, default=5.)  # 梯度剪裁的常数
    parser.add_argument('--weight_decay', type=float, default=1e-3)  # 权重衰减率

    # 实验设置
    parser.add_argument('--heterogeneity', type=str, choices=['mix', 'dir'], default='mix',
                        help='异构性类型：混合（mix）或 Dirichlet（dir）')  # 数据异构性类型
    parser.add_argument('--homo_ratio', type=float, default=1.)  # 同质性比例
    parser.add_argument('--dir_level', type=float, default=.3, help='Dirichlet 分布的超参数')  # Dirichlet 分布参数
    parser.add_argument('--dataset', type=str, choices=['cifar10', 'cifar100', 'mnist', 'fashion-mnist', 'emnist-letter', 'emnist-digit', 'shakespeare'],
                        default='cifar10', help='数据集（及相应的任务），目前仅支持 cifar10')  # 使用的数据集
    parser.add_argument('--dense_hid_dims', type=str, default='384-192')  # 密集隐藏层维度
    parser.add_argument('--conv_hid_dims', type=str, default='64-64')  # 卷积隐藏层维度
    parser.add_argument('--model', type=str, choices=['mlp', 'convnet', 'resnet'], default='convnet')  # 模型类型
    parser.add_argument('--learner', type=str, choices=['fed-avg', 'fed-pd', 'scaffold', 'ffgb-d', 'fedavg-d'], default='fed-pd')  # 学习者类型
    parser.add_argument('--formulation', type=str, choices=['imbalance-fl', 'ratioloss-fl', 'GHMC_loss'],
                        default='imbalance-fl', help='处理类别不平衡问题的公式')  # 处理类别不平衡的策略
    parser.add_argument('--n_workers', type=int, default=50)  # 客户端数量
    parser.add_argument('--n_workers_per_round', type=int, default=5)  # 每轮参与的客户端数量
    parser.add_argument('--l2_reg', type=float, default=-1.)  # L2 正则化参数

    # 类别不平衡设置
    parser.add_argument('--imbalance', action='store_true', help='在类别之间创建不平衡')  # 是否创建类别不平衡
    parser.add_argument('--n_minority', type=int, default=1, help='少数类别的数量')  # 少数类别的数量
    parser.add_argument('--reduce_to_ratio', type=float, default=1.)  # 数据减少比例

    # 一般超参数
    parser.add_argument('--local_lr', type=float, default=0.1)  # 本地学习率
    parser.add_argument('--global_lr', type=float, default=1.)  # 全局学习率
    parser.add_argument('--local_epoch', type=int, default=5)  # 本地训练轮数
    parser.add_argument('--client_step_per_epoch', type=int, default=5)  # 每轮客户端训练步数

    # "imbalance-fl" 配置的超参数
    parser.add_argument('--lambda_lr', type=float, default=1)  # lambda 学习率
    parser.add_argument('--tolerance_epsilon', type=float, default=1.)  # 容忍度
    parser.add_argument('--n_p_steps', type=int, default=5, help="PDFL 中每步对偶步的原始步数")  # PDFL 中的原始步数

    # fed-pd 配置的超参数
    parser.add_argument('--eta', type=float, default=10)  # 学习率因子
    parser.add_argument('--fed_pd_dual_lr', type=float, default=1)  # 联邦学习对偶学习率

    # 功能性联邦学习的一般超参数
    parser.add_argument('--local_dataloader_batch_size', type=int, default=50)  # 本地数据加载器批量大小
    parser.add_argument('--distill_dataloader_batch_size', type=int, default=50)  # 蒸馏数据加载器批量大小
    parser.add_argument('--dataset_distill', type=str,
                        choices=['cifar10', 'cifar100', 'mnist', 'fashion-mnist', 'emnist-letter', 'emnist-digit',
                                 'shakespeare'],
                        default='cifar10')  # 蒸馏数据集

    # FFGB-D 配置的超参数
    parser.add_argument('--functional_lr', type=float, default=10.)  # 功能性学习率
    parser.add_argument('--f_l2_reg', type=float, default=5e-3)  # 功能性L2正则化参数
    parser.add_argument('--local_steps', type=int, default=1)  # 本地训练步数
    parser.add_argument('--weak_learner_epoch', type=int, default=120)  # 弱学习者训练轮数
    parser.add_argument('--weak_learner_lr', type=float, default=1e-3)  # 弱学习者学习率
    parser.add_argument('--weak_learner_weight_decay', type=float, default=0)  # 弱学习者权重衰减

    # 差分隐私相关参数
    parser.add_argument('--initial_noise_scale', type=float, default=1.0, help='初始噪声尺度')
    parser.add_argument('--noise_decay_factor', type=float, default=0.9999, help='噪声缩减因子')

    # FEDAVG-D 配置的超参数
    parser.add_argument('--fedavg_d_local_lr', type=float, default=.01)  # FEDAVG-D 本地学习率
    parser.add_argument('--fedavg_d_local_epoch', type=int, default=50)  # FEDAVG-D 本地训练轮数
    parser.add_argument('--fedavg_d_weight_decay', type=float, default=1e-3)  # FEDAVG-D 权重衰减

    # 蒸馏算法配置
    parser.add_argument('--distill_oracle', type=str, choices=["kl", "l2"], default="l2")  # 蒸馏算法选择
    parser.add_argument('--distill_oracle_epoch', type=int, default=10)  # 蒸馏算法训练轮数
    parser.add_argument('--distill_oracle_lr', type=float, default=1e-3)  # 蒸馏算法学习率
    parser.add_argument('--distill_oracle_weight_decay', type=float, default=.001)  # 蒸馏算法权重衰减

    return parser  # 返回解析器对象
