# -*- coding: utf-8 -*-
import time

import torch
from utils.data_utils import load_dataset, make_dataloader, make_transforms, create_imbalance, split_dataset
from utils.logger_utils import Logger
from utils.test_utils import make_evaluate_fn, make_monitor_fn
from utils.model_utils import make_model
from utils.loss_utils import focal_loss
from core.fed_avg import FEDAVG
from core.fed_pd import FEDPD
from core.scaffold import SCAFFOLD
from config import make_parser
from torch.utils.tensorboard import SummaryWriter
import torch.nn.functional as F
import os, json
import warnings

# 忽略警告
warnings.filterwarnings("ignore")

# 定义支持的联邦学习算法
FEDERATED_LEARNERS = {
    'fed-avg': FEDAVG,
    'fed-pd' : FEDPD,
    'scaffold': SCAFFOLD,
}

# 定义支持的损失函数
LOSS_FNS = {
    'cross-entropy-loss': F.cross_entropy,
    'focal-loss': focal_loss
}

def main():
    # 1. 加载配置
    args = make_parser().parse_args()  # 解析命令行参数
    print(args)

    # 设置设备
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    loss_fn = LOSS_FNS[args.loss_fn]  # 选择损失函数

    # 定义实验和超参数设置
    level = args.homo_ratio if args.heterogeneity == "mix" else args.dir_level
    experiment_setup = f"FL_{args.heterogeneity}_{level}_{args.n_workers}_{args.n_workers_per_round}_{args.dataset}_{args.n_minority}_{args.reduce_to_ratio}_{args.model}_{args.weighted}_{args.loss_fn}"
    hyperparameter_setup = f"{args.learner}_{args.global_lr}_{args.local_lr}_{args.client_step_per_epoch}_{args.local_epoch}"
    if args.learner == "fed-pd":
        hyperparameter_setup += f"_{args.eta}_{args.fed_pd_dual_lr}"

    # 设置保存目录
    args.save_dir = 'output/%s/%s' % (experiment_setup, hyperparameter_setup)
    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)
    with open(args.save_dir + '/config.json', 'w') as f:
        json.dump(vars(args), f)  # 保存配置为 JSON 文件

    # 2. 准备数据集
    dataset_train, dataset_test, n_classes, n_channels, img_size = load_dataset(args.dataset)  # 加载训练和测试数据集
    if args.imbalance:
        assert(args.n_minority < n_classes)  # 确保少数类数量小于总类数量
        if args.n_minority == 1:
            reduce_classes = (0,)
        elif args.n_minority == 3:
            reduce_classes = (0, 2, 4)
        elif args.n_minority == 5:
            reduce_classes = (0, 2, 4, 6, 8)
        else:
            raise RuntimeError
        dataset_train = create_imbalance(dataset_train, reduce_classes=reduce_classes, reduce_to_ratio=args.reduce_to_ratio)  # 创建不平衡数据集

    # 数据转换（数据增强和标准化）
    transforms = make_transforms(args, args.dataset, train=True)
    local_datasets = split_dataset(args, dataset_train, transforms)  # 将数据集分割给不同的客户端
    local_dataloaders = [make_dataloader(args, "train", local_dataset) for local_dataset in local_datasets]  # 创建训练数据加载器

    # 测试数据转换和加载器
    transforms_test = make_transforms(args, args.dataset, train=False)
    dataset_test.transform = transforms_test
    test_dataloader = make_dataloader(args, "test", dataset_test)

    # 创建模型
    model = make_model(args, n_classes, n_channels, device, img_size)
    if args.load_model:  # 如果指定加载模型，则从文件加载模型权重
        model.load_state_dict(torch.load(f"model_{args.dataset}.pth"))

    # 定义评估函数
    test_fn_accuracy = make_evaluate_fn(test_dataloader, device, eval_type='accuracy', n_classes=n_classes, loss_fn=loss_fn)
    test_fn_class_wise_accuracy = make_evaluate_fn(test_dataloader, device, eval_type='class_wise_accuracy',
                                                   n_classes=n_classes)
    statistics_monitor_fn = make_monitor_fn()

    # 3. 准备日志记录器
    tb_file = args.save_dir + f'/{time.time()}'
    print(f"writing to {tb_file}")
    writer = SummaryWriter(tb_file)  # TensorBoard 日志文件
    logger_accuracy = Logger(writer, test_fn_accuracy, test_metric='accuracy')  # 准确率日志记录器
    logger_class_wise_accuracy = Logger(writer, test_fn_class_wise_accuracy, test_metric='class_wise_accuracy')  # 类别准确率日志记录器
    logger_monitor = Logger(writer, statistics_monitor_fn, test_metric='model_monitor')  # 模型监视日志记录器
    loggers = [logger_accuracy, logger_class_wise_accuracy, logger_monitor]

    # 4. 运行加权联邦学习
    if args.weighted:
        weights = [1.] * args.n_workers  # 如果使用加权学习，初始化客户端权重
        weights[0] = 2.
    else:
        weights = [1.] * args.n_workers  # 否则，所有客户端权重相等
    weights_sum = sum(weights)
    weights = [weight/weights_sum*args.n_workers for weight in weights]  # 归一化权重

    # 实例化联邦学习算法
    make_fed_learner = FEDERATED_LEARNERS[args.learner]
    fed_learner = make_fed_learner(model, local_dataloaders, loss_fn, loggers, args, device)

    # 开始训练
    fed_learner.fit(weights)

    # # 5. 保存模型
    # save_model(args, fed_learner)

if __name__ == '__main__':
    main()


