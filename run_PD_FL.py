import time
import torch
from utils.data_utils import load_dataset, make_dataloader, split_dataset, create_imbalance, get_auxiliary_data, make_transforms
from utils.model_utils import make_model
from utils.logger_utils import Logger
from utils.test_utils import make_evaluate_fn, make_monitor_fn
from core.fed_avg import FEDAVG
from core.fed_pd import FEDPD
from core.imbalance_fl import ImbalanceFL
from core.ratio_loss_fl import RatioLossFL
from torch.utils.tensorboard import SummaryWriter
from config import make_parser
import os
import json

# 定义支持的联邦学习算法
FEDERATED_LEARNERS = {
    'fed-avg': FEDAVG,
    'fed-pd': FEDPD
}

# 定义支持的原始对偶联邦学习算法
PD_FEDERATED_LEARNERS = {
    'imbalance-fl': ImbalanceFL,
    'ratioloss-fl': RatioLossFL
}

def main():
    # 1. 加载配置
    args = make_parser().parse_args()
    print(args)

    # 设置设备
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    loss = torch.nn.functional.cross_entropy  # 使用交叉熵损失函数

    # 设置实验名称和超参数设置
    level = args.homo_ratio if args.heterogeneity == "mix" else args.dir_level
    experiment_setup = f"Class_Imbalance_FL_{args.formulation}_{args.heterogeneity}_{level}_{args.n_workers}_{args.n_workers_per_round}_{args.dataset}_{args.n_minority}_{args.reduce_to_ratio}_{args.model}"
    hyperparameter_setup = f"{args.learner}_{args.global_lr}_{args.local_lr}_{args.lambda_lr}_{args.n_p_steps}_{args.tolerance_epsilon}_{args.client_step_per_epoch}_{args.local_epoch}"
    if args.learner == "fed-pd":
        hyperparameter_setup += f"_{args.eta}_{args.fed_pd_dual_lr}"

    # 设置保存目录
    args.save_dir = 'output/%s/%s' % (experiment_setup, hyperparameter_setup)
    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)
    with open(args.save_dir+'/config.json', 'w') as f:
        json.dump(vars(args), f)  # 保存配置文件为 JSON 格式

    # 2. 准备数据集
    dataset_train, dataset_test, n_classes, n_channels, img_size = load_dataset(args.dataset)  # 加载训练和测试数据集

    if args.imbalance:  # 如果设置了不平衡选项
        assert (args.n_minority < n_classes)  # 检查少数类的数量
        if args.n_minority == 1:
            reduce_classes = (0,)
        elif args.n_minority == 3:
            reduce_classes = (0, 2, 4)
        elif args.n_minority == 5:
            reduce_classes = (0, 2, 4, 6, 8)
        else:
            raise RuntimeError
        dataset_train = create_imbalance(dataset_train, reduce_classes=reduce_classes, reduce_to_ratio=args.reduce_to_ratio)  # 创建不平衡数据集

    # 数据增强和标准化
    transforms = make_transforms(args, args.dataset, train=True)
    local_datasets = split_dataset(args, dataset_train, transforms)  # 将训练数据集分割为多个子集
    local_dataloaders = [make_dataloader(args, "train", local_dataset) for local_dataset in local_datasets]  # 创建训练数据加载器

    # 测试数据转换和加载器
    transforms_test = make_transforms(args, args.dataset, train=False)
    dataset_test.transform = transforms_test
    test_dataloader = make_dataloader(args, "test", dataset_test)

    # 创建模型
    model = make_model(args, n_classes, n_channels, device, img_size)

    # 定义评估函数
    test_fn_accuracy = make_evaluate_fn(test_dataloader, device, eval_type='accuracy', n_classes=n_classes, loss_fn=loss)
    test_fn_class_wise_accuracy = make_evaluate_fn(test_dataloader, device, eval_type='class_wise_accuracy', n_classes=n_classes)
    statistics_monitor_fn = make_monitor_fn()

    # 3. 准备日志记录器
    tb_file = args.save_dir + f'/{time.time()}'
    print(f"writing to {tb_file}")
    writer = SummaryWriter(tb_file)  # TensorBoard 日志记录器
    logger_accuracy = Logger(writer, test_fn_accuracy, test_metric='accuracy')  # 准确率日志
    logger_class_wise_accuracy = Logger(writer, test_fn_class_wise_accuracy, test_metric='class_wise_accuracy')  # 类别准确率日志
    logger_monitor = Logger(writer, statistics_monitor_fn, test_metric='model_monitor')  # 模型监视日志
    loggers = [logger_accuracy, logger_class_wise_accuracy, logger_monitor]

    # 4. 运行原始对偶联邦学习
    make_pd_fed_learner = PD_FEDERATED_LEARNERS[args.formulation]
    make_fed_learner = FEDERATED_LEARNERS[args.learner]

    # 初始化联邦学习算法
    fed_learner = make_fed_learner(init_model=model,
                                   client_dataloaders=local_dataloaders,
                                   loss=loss,
                                   loggers=None,
                                   config=args,
                                   device=device
                                   )

    # 获取辅助数据
    n_aux = 5
    auxiliary_data = get_auxiliary_data(args, transforms_test, dataset_train, n_classes, n_aux) if args.formulation == "ratioloss-fl" else None

    # 初始化原始对偶联邦学习算法
    pd_fed_learner = make_pd_fed_learner(fed_learner, args, loggers, auxiliary_data)

    # 开始训练
    pd_fed_learner.fit()

    # # 4. 保存模型
    # save_model(args, fed_learner)

if __name__ == '__main__':
    main()
