import torch.utils.data
from torch.utils.tensorboard import SummaryWriter
from utils.loss_utils import Dx_cross_entropy
from config import make_parser
from utils.data_utils import load_dataset, make_transforms, make_dataloader, split_dataset
from utils.model_utils import make_model as _make_model
from core.ffgb_distill import FFGB_D
from core.fedavg_distill import FEDAVG_D
from utils.logger_utils import make_evaluate_fn, make_monitor_fn, Logger
import json
import time
import os

# 定义联邦学习算法字典，根据选定的算法类型来实例化相应的类
FEDERATED_LEARNERS = {
    'ffgb-d': FFGB_D,
    'fedavg-d': FEDAVG_D
}

if __name__ == '__main__':
    # 1. 加载配置
    args = make_parser().parse_args()  # 解析命令行参数
    print(args)  # 打印配置参数

    # 设备设置
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")  # 根据可用性选择设备

    # 定义损失函数
    Dx_loss = Dx_cross_entropy
    loss = torch.nn.functional.cross_entropy

    # 实验和超参数设置
    level = args.homo_ratio if args.heterogeneity == "mix" else args.dir_level
    experiment_setup = f"FFL_{args.heterogeneity}_{level}_{args.n_workers}_{args.n_workers_per_round}_{args.dataset}_{args.model}"
    hyperparameter_setup = f"{args.learner}_{args.local_dataloader_batch_size}_{args.distill_dataloader_batch_size}"
    
    if args.learner == "ffgb-d":
        hyperparameter_setup += f"_{args.local_steps}_{args.functional_lr}_{args.f_l2_reg}_{args.weak_learner_epoch}_{args.weak_learner_lr}_{args.weak_learner_weight_decay}"
    elif args.learner == 'fedavg-d':
        hyperparameter_setup += f"_{args.fedavg_d_local_lr}_{args.fedavg_d_local_epoch}_{args.fedavg_d_weight_decay}"
    else:
        raise NotImplementedError

    # 设置保存目录
    args.save_dir = 'output/%s/%s' % (experiment_setup, hyperparameter_setup)
    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)
    with open(args.save_dir + '/config.json', 'w') as f:
        json.dump(vars(args), f)  # 保存配置为 JSON 文件

    # 2. 准备数据集
    dataset_trn, dataset_tst, n_classes, n_channels, img_size = load_dataset(args.dataset)  # 加载训练和测试数据集
    dataset_distill, _, _, _, _ = load_dataset(args.dataset_distill)  # 加载蒸馏数据集

    # 数据转换（数据增强和标准化）
    transforms = make_transforms(args, args.dataset, train=True)
    local_datasets = split_dataset(args, dataset_trn, transforms)  # 分割数据集给不同的客户端
    client_dataloaders = [make_dataloader(args, "train", local_dataset) for local_dataset in local_datasets]  # 创建训练数据加载器

    # 测试集转换和数据加载器
    transforms_test = make_transforms(args, args.dataset, train=False)
    dataset_tst.transform = transforms_test
    test_dataloader = make_dataloader(args, "test", dataset_tst)

    # 蒸馏数据集转换和数据加载器
    transforms_distill = make_transforms(args, args.dataset_distill, train=True)
    dataset_distill.transform = transforms_distill
    if args.dataset_distill == 'emnist-digit' or args.dataset_distill == 'emnist-letter':
        distill_dataloader = make_dataloader(args, "distill", dataset_distill, shuffle=False)
    else:
        distill_dataloader = make_dataloader(args, "distill", dataset_distill, shuffle=True)

    # 定义评估函数
    test_fn_accuracy = make_evaluate_fn(test_dataloader, device, eval_type='accuracy', n_classes=n_classes,
                                        loss_fn=loss)
    statistics_monitor_fn = make_monitor_fn()

    # 3. 准备日志记录器
    tb_file = args.save_dir + f'/{time.time()}'
    print(f"writing to {tb_file}")
    writer = SummaryWriter(tb_file)  # TensorBoard 日志文件
    logger_accuracy = Logger(writer, test_fn_accuracy, test_metric='accuracy')  # 准确率日志记录器
    logger_monitor = Logger(writer, statistics_monitor_fn, test_metric='model_monitor')  # 模型监视日志记录器
    loggers = [logger_accuracy, logger_monitor]

    # 4. 运行功能性联邦学习
    weights = [1.] * args.n_workers  # 初始化客户端权重
    weights_sum = sum(weights)
    weights = [weight / weights_sum * args.n_workers for weight in weights]  # 归一化权重

    # 创建模型
    make_model = lambda: _make_model(args, n_classes, n_channels, device, img_size)
    model_init = make_model().to(device)  # 确保模型被移动到设备上

    # 实例化联邦学习算法
    make_fed_learner = FEDERATED_LEARNERS[args.learner]
    fed_learner = make_fed_learner(model_init, make_model, client_dataloaders, distill_dataloader, Dx_loss, loggers, args, device)

    # 开始训练
    fed_learner.fit(weights)

    # # 5. 保存模型
    # if args.save_model:
    #     model_file = f"./model_{args.dataset}.pth"
    #     torch.save(fed_learner.server_state.model.state_dict(), model_file)
