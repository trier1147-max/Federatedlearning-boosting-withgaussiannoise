#P_FL

python run_FL.py  --homo_ratio 0.1 --n_workers_per_round 50 --reduce_to_ratio .2 --learner fed-pd --local_lr 1e-1 --local_epoch 5 --client_step_per_epoch 20 --eta 100 --use_ray --fed_pd_dual_lr 1 --imbalance
python run_FL.py  --homo_ratio 0.1 --n_workers_per_ round 50 --reduce_to_ratio .2\
                  --learner fed-avg --local_lr 1e-1 --local_epoch 5 --client_step_per_epoch 5\
                  --use_ray --imbalance --use_gradient_clip

#FEDAVG
一、EMINIST-LETTER
python run_FL.py --device cuda --homo_ratio 0.1 --n_workers_per_round 100 --learner fed-avg --local_lr 1e-1 --local_epoch 5 --client_step_per_epoch 5 --dataset emnist-letter --use_ray --imbalance --use_gradient_clip --n_global_rounds 300
writing to output/FL_mix_0.1_50_100_emnist-letter_1_1.0_convnet_False_cross-entropy-loss/fed-avg_1.0_0.1_5_5/1730390114.2832804
python -m tensorboard.main --logdir_spec=no_gauss:"C:\Users\14304\Desktop\graduate-project\code bag with chinese explaination\output\FL_mix_0.1_50_100_emnist-letter_1_1.0_convnet_False_cross-entropy-loss\fed-avg_1.0_0.1_5_5\1730390114.2832804"

二、CIFAR100
python run_FL.py --device cuda --homo_ratio 0.1 --n_workers_per_round 100 --learner fed-avg --local_lr 1e-1 --local_epoch 5 --client_step_per_epoch 5 --dataset cifar100 --use_ray --imbalance --use_gradient_clip --n_global_rounds 300
writing to output/FL_mix_0.1_50_100_cifar100_1_1.0_convnet_False_cross-entropy-loss/fed-avg_1.0_0.1_5_5/1730440808.327336
python -m tensorboard.main --logdir_spec=no_gauss:"C:\Users\14304\Desktop\graduate-project\code bag with chinese explaination\output\FL_mix_0.1_50_100_cifar100_1_1.0_convnet_False_cross-entropy-loss\fed-avg_1.0_0.1_5_5\1730440808.327336"

#FEDAVG_DISTILL
一、LETTER
python run_FFL.py --device cuda --homo_ratio 0.1 --n_workers_per_round 100 --learner fedavg-d --local_lr 1e-1 --local_epoch 5 --client_step_per_epoch 5 --dataset emnist-letter --dataset_distill emnist-digit --use_ray --imbalance --use_gradient_clip --n_global_rounds 100 --functional_lr 10 --distill_oracle l2 --distill_oracle_epoch 10 --distill_oracle_lr 1e-3 --distill_oracle_weight_decay 0
writing to output/FFL_mix_0.1_50_100_emnist-letter_convnet/fedavg-d_50_50_0.01_50_0.001/1730534449.3144233
python -m tensorboard.main --logdir_spec=no_gauss:"C:\Users\14304\Desktop\graduate-project\code bag with chinese explaination\output\FFL_mix_0.1_50_100_emnist-letter_convnet\fedavg-d_50_50_0.01_50_0.001\1730534449.3144233"
二、CIFAR100
python run_FFL.py --device cuda --homo_ratio 0.1 --n_workers_per_round 100 --learner fedavg-d --local_lr 1e-1 --local_epoch 5 --client_step_per_epoch 5 --dataset cifar100 --dataset_distill cifar10 --use_ray --imbalance --use_gradient_clip --n_global_rounds 100 --functional_lr 10 --distill_oracle l2 --distill_oracle_epoch 10 --distill_oracle_lr 1e-3 --distill_oracle_weight_decay 0
writing to output/FFL_mix_0.1_50_100_cifar100_convnet/fedavg-d_50_50_0.01_50_0.001/1730601320.307076




python run_FFL.py --device cuda --use_ray --n_global_rounds 20 --test_batch_size 1000 --learner ffgb-d --dataset emnist-letter --dataset_distill emnist-digit --homo_ratio .1 --n_workers 100 --n_workers_per_round 100 --functional_lr 10 --f_l2_reg 5e-3 --local_steps 1 --weak_learner_epoch 120 --weak_learner_lr 1e-3 --weak_learner_weight_decay 0 --distill_oracle l2 --distill_oracle_epoch 10 --distill_oracle_lr 1e-3 --distill_oracle_weight_decay 0 --dense_hid_dims 120-84 --conv_hid_dims 64-64

python run_FFL.py --device cuda --use_ray --n_global_rounds 5 --test_batch_size 1000 --learner ffgb-d --dataset emnist-letter --dataset_distill emnist-digit --homo_ratio .1 --n_workers 100 --n_workers_per_round 100 --functional_lr 10 --f_l2_reg 5e-3 --local_steps 1 --weak_learner_epoch 120 --weak_learner_lr 1e-3 --weak_learner_weight_decay 0 --distill_oracle l2 --distill_oracle_epoch 10 --distill_oracle_lr 1e-3 --distill_oracle_weight_decay 0 --dense_hid_dims 120-84 --conv_hid_dims 64-64 --sigma 12.11
#writing to output/FFL_mix_0.1_100_100_emnist-letter_convnet/ffgb-d_50_50_1_10.0_0.005_120_0.001_0.0/1725432382.5433776
python run_FFL.py --device cuda --use_ray --n_global_rounds 5 --test_batch_size 1000 --learner ffgb-d --dataset emnist-letter --dataset_distill emnist-digit --homo_ratio .1 --n_workers 100 --n_workers_per_round 100 --functional_lr 10 --f_l2_reg 5e-3 --local_steps 1 --weak_learner_epoch 120 --weak_learner_lr 1e-3 --weak_learner_weight_decay 0 --distill_oracle l2 --distill_oracle_epoch 10 --distill_oracle_lr 1e-3 --distill_oracle_weight_decay 0 --dense_hid_dims 120-84 --conv_hid_dims 64-64
python run_FFL.py --device cuda --use_ray --n_global_rounds 5 --test_batch_size 1000 --learner ffgb-d --dataset emnist-letter --dataset_distill emnist-digit --homo_ratio .1 --n_workers 100 --n_workers_per_round 100 --functional_lr 10 --f_l2_reg 5e-3 --local_steps 1 --weak_learner_epoch 120 --weak_learner_lr 1e-3 --weak_learner_weight_decay 0 --distill_oracle l2 --distill_oracle_epoch 10 --distill_oracle_lr 1e-3 --distill_oracle_weight_decay 0 --dense_hid_dims 120-84 --conv_hid_dims 64-64 --sigma 4.844
python run_FFL.py --device cuda --use_ray --n_global_rounds 5 --test_batch_size 1000 --learner ffgb-d --dataset emnist-letter --dataset_distill emnist-digit --homo_ratio .1 --n_workers 100 --n_workers_per_round 100 --functional_lr 10 --f_l2_reg 5e-3 --local_steps 1 --weak_learner_epoch 120 --weak_learner_lr 1e-3 --weak_learner_weight_decay 0 --distill_oracle l2 --distill_oracle_epoch 10 --distill_oracle_lr 1e-3 --distill_oracle_weight_decay 0 --dense_hid_dims 120-84 --conv_hid_dims 64-64 --sigma 1.22
python run_FFL.py --device cuda --use_ray --n_global_rounds 5 --test_batch_size 1000 --learner ffgb-d --dataset emnist-letter --dataset_distill emnist-digit --homo_ratio .1 --n_workers 100 --n_workers_per_round 100 --functional_lr 10 --f_l2_reg 5e-3 --local_steps 1 --weak_learner_epoch 120 --weak_learner_lr 1e-3 --weak_learner_weight_decay 0 --distill_oracle l2 --distill_oracle_epoch 10 --distill_oracle_lr 1e-3 --distill_oracle_weight_decay 0 --dense_hid_dims 120-84 --conv_hid_dims 64-64 --sigma 0.1
python run_FFL.py --device cuda --use_ray --n_global_rounds 5 --test_batch_size 1000 --learner ffgb-d --dataset emnist-letter --dataset_distill emnist-digit --homo_ratio .1 --n_workers 100 --n_workers_per_round 100 --functional_lr 10 --f_l2_reg 5e-3 --local_steps 1 --weak_learner_epoch 120 --weak_learner_lr 1e-3 --weak_learner_weight_decay 0 --distill_oracle l2 --distill_oracle_epoch 10 --distill_oracle_lr 1e-3 --distill_oracle_weight_decay 0 --dense_hid_dims 120-84 --conv_hid_dims 64-64 --sigma 0.2


python -m tensorboard.main --logdir_spec=no_gauss:"C:\Users\14304\Desktop\graduate-project\code bag with chinese explaination\output\FFL_mix_0.1_100_100_emnist-letter_convnet\ffgb-d_50_50_1_10.0_0.005_120_0.001_0.0\no-gaussnoised",sigma_1.22:"C:\Users\14304\Desktop\graduate-project\code bag with chinese explaination\output\FFL_mix_0.1_100_100_emnist-letter_convnet\ffgb-d_50_50_1_10.0_0.005_120_0.001_0.0\sigma1.22"

#弱学习器噪声机制
#一、没有噪声添加，全局20轮。
python run_FFL.py --device cuda --use_ray --n_global_rounds 20 --test_batch_size 1000 --learner ffgb-d --dataset emnist-letter --dataset_distill emnist-digit --homo_ratio .1 --n_workers 100 --n_workers_per_round 100 --functional_lr 10 --f_l2_reg 5e-3 --local_steps 1 --weak_learner_epoch 120 --weak_learner_lr 1e-3 --weak_learner_weight_decay 0 --distill_oracle l2 --distill_oracle_epoch 10 --distill_oracle_lr 1e-3 --distill_oracle_weight_decay 0 --dense_hid_dims 120-84 --conv_hid_dims 64-64 --initial_noise_scale 0 --noise_decay_factor 0
writing to output/FFL_mix_0.1_100_100_emnist-letter_convnet/ffgb-d_50_50_1_10.0_0.005_120_0.001_0.0/1729686315.454439

#二、没有噪声添加，全局5轮。
python run_FFL.py --device cuda --use_ray --n_global_rounds 5 --test_batch_size 1000 --learner ffgb-d --dataset emnist-letter --dataset_distill emnist-digit --homo_ratio .1 --n_workers 100 --n_workers_per_round 100 --functional_lr 10 --f_l2_reg 5e-3 --local_steps 1 --weak_learner_epoch 120 --weak_learner_lr 1e-3 --weak_learner_weight_decay 0 --distill_oracle l2 --distill_oracle_epoch 10 --distill_oracle_lr 1e-3 --distill_oracle_weight_decay 0 --dense_hid_dims 120-84 --conv_hid_dims 64-64 --initial_noise_scale 0 --noise_decay_factor 0
writing to output/FFL_mix_0.1_100_100_emnist-letter_convnet/ffgb-d_50_50_1_10.0_0.005_120_0.001_0.0/1729734264.8873532

#三、噪声添加，noise_scale=1,decay=0.5,全局5轮。
python run_FFL.py --device cuda --use_ray --n_global_rounds 5 --test_batch_size 1000 --learner ffgb-d --dataset emnist-letter --dataset_distill emnist-digit --homo_ratio .1 --n_workers 100 --n_workers_per_round 100 --functional_lr 10 --f_l2_reg 5e-3 --local_steps 1 --weak_learner_epoch 120 --weak_learner_lr 1e-3 --weak_learner_weight_decay 0 --distill_oracle l2 --distill_oracle_epoch 10 --distill_oracle_lr 1e-3 --distill_oracle_weight_decay 0 --dense_hid_dims 120-84 --conv_hid_dims 64-64 --initial_noise_scale 1 --noise_decay_factor 0.5
writing to output/FFL_mix_0.1_100_100_emnist-letter_convnet/ffgb-d_50_50_1_10.0_0.005_120_0.001_0.0/1729765267.3413079

#四、噪声添加，noise_scale=5,decay=0.85,全局20轮。
python run_FFL.py --device cuda --use_ray --n_global_rounds 20 --test_batch_size 1000 --learner ffgb-d --dataset emnist-letter --dataset_distill emnist-digit --homo_ratio .1 --n_workers 100 --n_workers_per_round 100 --functional_lr 10 --f_l2_reg 5e-3 --local_steps 1 --weak_learner_epoch 120 --weak_learner_lr 1e-3 --weak_learner_weight_decay 0 --distill_oracle l2 --distill_oracle_epoch 10 --distill_oracle_lr 1e-3 --distill_oracle_weight_decay 0 --dense_hid_dims 120-84 --conv_hid_dims 64-64 --initial_noise_scale 5 --noise_decay_factor 0.85
writing to output/FFL_mix_0.1_100_100_emnist-letter_convnet/ffgb-d_50_50_1_10.0_0.005_120_0.001_0.0/1729789075.8774474

#五、噪声添加，noise_scale=24.22,decay=0.85,全局20轮。
python run_FFL.py --device cuda --use_ray --n_global_rounds 20 --test_batch_size 1000 --learner ffgb-d --dataset emnist-letter --dataset_distill emnist-digit --homo_ratio .1 --n_workers 100 --n_workers_per_round 100 --functional_lr 10 --f_l2_reg 5e-3 --local_steps 1 --weak_learner_epoch 120 --weak_learner_lr 1e-3 --weak_learner_weight_decay 0 --distill_oracle l2 --distill_oracle_epoch 10 --distill_oracle_lr 1e-3 --distill_oracle_weight_decay 0 --dense_hid_dims 120-84 --conv_hid_dims 64-64 --initial_noise_scale 24.22 --noise_decay_factor 0.85
writing to output/FFL_mix_0.1_100_100_emnist-letter_convnet/ffgb-d_50_50_1_10.0_0.005_120_0.001_0.0/1729870082.0327644


#比较效果
#一、标准差0，轮次5；标注差1，衰弱率0.5，轮次5
python -m tensorboard.main --logdir_spec=no_gauss:"C:\Users\14304\Desktop\graduate-project\code bag with chinese explaination\output\FFL_mix_0.1_100_100_emnist-letter_convnet\ffgb-d_50_50_1_10.0_0.005_120_0.001_0.0\scale.0-global.5",sigma_1de_0.5:"C:\Users\14304\Desktop\graduate-project\code bag with chinese explaination\output\FFL_mix_0.1_100_100_emnist-letter_convnet\ffgb-d_50_50_1_10.0_0.005_120_0.001_0.0\scale.1-decay.0.5-global.5"

#二、标准差0，轮次20；标注差4，衰弱率0.85，轮次20
python -m tensorboard.main --logdir_spec=scale.0:"C:\Users\14304\Desktop\graduate-project\code bag with chinese explaination\output\FFL_mix_0.1_100_100_emnist-letter_convnet\ffgb-d_50_50_1_10.0_0.005_120_0.001_0.0\scale.5-decay.0.85-global.20",sigma_5de_0.85:"C:\Users\14304\Desktop\graduate-project\code bag with chinese explaination\output\FFL_mix_0.1_100_100_emnist-letter_convnet\ffgb-d_50_50_1_10.0_0.005_120_0.001_0.0\scale.0-global.20"

#三、标准差0，轮次20；标注差24.22，衰弱率0.85，轮次20
python -m tensorboard.main --logdir_spec=scale.0:"C:\Users\14304\Desktop\graduate-project\code bag with chinese explaination\output\FFL_mix_0.1_100_100_emnist-letter_convnet\ffgb-d_50_50_1_10.0_0.005_120_0.001_0.0\scale.5-decay.0.85-global.20",sigma_24.22de_0.85:"C:\Users\14304\Desktop\graduate-project\code bag with chinese explaination\output\FFL_mix_0.1_100_100_emnist-letter_convnet\ffgb-d_50_50_1_10.0_0.005_120_0.001_0.0\scale.24.22-decay.0.85-global.20"

python -m tensorboard.main --logdir_spec=scale.0:"C:\Users\14304\Desktop\graduate-project\code bag with chinese explaination\output\FL_mix_0.1_50_5_cifar10_1_0.5_convnet_False_cross-entropy-loss\fed-pd_1.0_0.1_1_1_10.0_1.0\1724757865.940652"

#梯度噪声机制
#一、noise_scale=5,decay=0.85,全局5轮。 dataset emnist-letter --dataset_distill emnist-digit
python run_FFL.py --device cuda --use_ray --n_global_rounds 5 --test_batch_size 1000 --learner ffgb-d --dataset emnist-letter --dataset_distill emnist-digit --homo_ratio .1 --n_workers 100 --n_workers_per_round 100 --functional_lr 10 --f_l2_reg 5e-3 --local_steps 1 --weak_learner_epoch 120 --weak_learner_lr 1e-3 --weak_learner_weight_decay 0 --distill_oracle l2 --distill_oracle_epoch 10 --distill_oracle_lr 1e-3 --distill_oracle_weight_decay 0 --dense_hid_dims 120-84 --conv_hid_dims 64-64 --initial_noise_scale 5 --noise_decay_factor 0.85
writing to output/FFL_mix_0.1_100_100_emnist-letter_convnet/ffgb-d_50_50_1_10.0_0.005_120_0.001_0.0/1729922426.954324

#二、noise_scale=4.84,decay=0.85,全局20轮。dataset emnist-letter --dataset_distill emnist-digit
python run_FFL.py --device cuda --use_ray --n_global_rounds 20 --test_batch_size 1000 --learner ffgb-d --dataset emnist-letter --dataset_distill emnist-digit --homo_ratio .1 --n_workers 100 --n_workers_per_round 100 --functional_lr 10 --f_l2_reg 5e-3 --local_steps 1 --weak_learner_epoch 120 --weak_learner_lr 1e-3 --weak_learner_weight_decay 0 --distill_oracle l2 --distill_oracle_epoch 10 --distill_oracle_lr 1e-3 --distill_oracle_weight_decay 0 --dense_hid_dims 120-84 --conv_hid_dims 64-64 --initial_noise_scale 5 --noise_decay_factor 0.85
writing to output/FFL_mix_0.1_100_100_emnist-letter_convnet/ffgb-d_50_50_1_10.0_0.005_120_0.001_0.0/1729957776.4134505

#三、noise_scale=11.22,decay=0.85,全局20轮。dataset emnist-letter --dataset_distill emnist-digit
python run_FFL.py --device cuda --use_ray --n_global_rounds 20 --test_batch_size 1000 --learner ffgb-d --dataset emnist-letter --dataset_distill emnist-digit --homo_ratio .1 --n_workers 100 --n_workers_per_round 100 --functional_lr 10 --f_l2_reg 5e-3 --local_steps 1 --weak_learner_epoch 120 --weak_learner_lr 1e-3 --weak_learner_weight_decay 0 --distill_oracle l2 --distill_oracle_epoch 10 --distill_oracle_lr 1e-3 --distill_oracle_weight_decay 0 --dense_hid_dims 120-84 --conv_hid_dims 64-64 --initial_noise_scale 11.22 --noise_decay_factor 0.85
writing to output/FFL_mix_0.1_100_100_emnist-letter_convnet/ffgb-d_50_50_1_10.0_0.005_120_0.001_0.0/1730306528.5700366
#梯度噪声机制比较效果
python -m tensorboard.main --logdir_spec=无噪声:"C:\Users\14304\Desktop\graduate-project\code bag with chinese explaination\output\FFL_mix_0.1_100_100_emnist-letter_convnet\ffgb-d_50_50_1_10.0_0.005_120_0.001_0.0\scale.0-global.20",标准差4.84:"C:\Users\14304\Desktop\graduate-project\code bag with chinese explaination\output\FFL_mix_0.1_100_100_emnist-letter_convnet\ffgb-d_50_50_1_10.0_0.005_120_0.001_0.0\ti-noise_scale.4.84-de_0.85-gl20",标准差12.11:"C:\Users\14304\Desktop\graduate-project\code bag with chinese explaination\output\FFL_mix_0.1_100_100_emnist-letter_convnet\ffgb-d_50_50_1_10.0_0.005_120_0.001_0.0\ti-noise_scale.12.11-de.0.85-gl.20"



#一、noise_scale=5,decay=0.85,全局20轮。 dataset cifar100 --dataset_distill cifar10
python run_FFL.py --device cuda --use_ray --n_global_rounds 20 --test_batch_size 1000 --learner ffgb-d --dataset cifar100 --dataset_distill cifar10 --homo_ratio .1 --n_workers 100 --n_workers_per_round 100 --functional_lr 10 --f_l2_reg 5e-3 --local_steps 1 --weak_learner_epoch 120 --weak_learner_lr 1e-3 --weak_learner_weight_decay 0 --distill_oracle l2 --distill_oracle_epoch 10 --distill_oracle_lr 1e-3 --distill_oracle_weight_decay 0 --dense_hid_dims 120-84 --conv_hid_dims 64-64 --initial_noise_scale 5 --noise_decay_factor 0.85
writing to output/FFL_mix_0.1_100_100_cifar100_convnet/ffgb-d_50_50_1_10.0_0.005_120_0.001_0.0/1730096359.1419873

#二、noise_scale=0,decay=0,全局20轮。 dataset cifar100 --dataset_distill cifar10
python run_FFL.py --device cuda --use_ray --n_global_rounds 20 --test_batch_size 1000 --learner ffgb-d --dataset cifar100 --dataset_distill cifar10 --homo_ratio .1 --n_workers 100 --n_workers_per_round 100 --functional_lr 10 --f_l2_reg 5e-3 --local_steps 1 --weak_learner_epoch 120 --weak_learner_lr 1e-3 --weak_learner_weight_decay 0 --distill_oracle l2 --distill_oracle_epoch 10 --distill_oracle_lr 1e-3 --distill_oracle_weight_decay 0 --dense_hid_dims 120-84 --conv_hid_dims 64-64 --initial_noise_scale 0 --noise_decay_factor 0
writing to output/FFL_mix_0.1_100_100_cifar100_convnet/ffgb-d_50_50_1_10.0_0.005_120_0.001_0.0/1730166751.4424512

#三、noise_scale=5,decay=0.85,全局20轮。 dataset cifar100 --dataset_distill cifar10
python run_FFL.py --device cuda --use_ray --n_global_rounds 20 --test_batch_size 1000 --learner ffgb-d --dataset cifar100 --dataset_distill cifar10 --homo_ratio .1 --n_workers 100 --n_workers_per_round 100 --functional_lr 10 --f_l2_reg 5e-3 --local_steps 1 --weak_learner_epoch 120 --weak_learner_lr 1e-3 --weak_learner_weight_decay 0 --distill_oracle l2 --distill_oracle_epoch 10 --distill_oracle_lr 1e-3 --distill_oracle_weight_decay 0 --dense_hid_dims 120-84 --conv_hid_dims 64-64 --initial_noise_scale 11.22 --noise_decay_factor 0.85
writing to output/FFL_mix_0.1_100_100_cifar100_convnet/ffgb-d_50_50_1_10.0_0.005_120_0.001_0.0/1730217179.6859684

python -m tensorboard.main --logdir_spec=no_gauss:"C:\Users\14304\Desktop\graduate-project\code bag with chinese explaination\output\FFL_mix_0.1_100_100_cifar100_convnet\ffgb-d_50_50_1_10.0_0.005_120_0.001_0.0\1730166751.4424512",sigma_5de_0.85:"C:\Users\14304\Desktop\graduate-project\code bag with chinese explaination\output\FFL_mix_0.1_100_100_cifar100_convnet\ffgb-d_50_50_1_10.0_0.005_120_0.001_0.0\1730096359.1419873",sigma_11.22de_0.85:"C:\Users\14304\Desktop\graduate-project\code bag with chinese explaination\output\FFL_mix_0.1_100_100_cifar100_convnet\ffgb-d_50_50_1_10.0_0.005_120_0.001_0.0\1730217179.6859684"





python run_FFL.py --device cuda --use_ray --n_global_rounds 20 --test_batch_size 1000 --learner ffgb-d --dataset cifar10 --dataset_distill cifar100 --homo_ratio .1 --n_workers 100 --n_workers_per_round 100 --functional_lr 10 --f_l2_reg 5e-3 --local_steps 1 --weak_learner_epoch 120 --weak_learner_lr 1e-3 --weak_learner_weight_decay 0 --distill_oracle l2 --distill_oracle_epoch 10 --distill_oracle_lr 1e-3 --distill_oracle_weight_decay 0 --dense_hid_dims 120-84 --conv_hid_dims 64-64 --initial_noise_scale 5 --noise_decay_factor 0.85

#比较效果
#一、标准差0，轮次5；标注差5，衰弱率0.85，轮次5
python -m tensorboard.main --logdir_spec=no_gauss:"C:\Users\14304\Desktop\graduate-project\code bag with chinese explaination\output\FFL_mix_0.1_100_100_emnist-letter_convnet\ffgb-d_50_50_1_10.0_0.005_120_0.001_0.0\scale.0-global.5",sigma_5de_0.85:"C:\Users\14304\Desktop\graduate-project\code bag with chinese explaination\output\FFL_mix_0.1_100_100_emnist-letter_convnet\ffgb-d_50_50_1_10.0_0.005_120_0.001_0.0\ti-noise_scale.5-de_0.85"

#一、标准差0，轮次20；标注差5，衰弱率0.5，轮次20
python -m tensorboard.main --logdir_spec=no_gauss:"C:\Users\14304\Desktop\graduate-project\code bag with chinese explaination\output\FFL_mix_0.1_100_100_emnist-letter_convnet\ffgb-d_50_50_1_10.0_0.005_120_0.001_0.0\scale.0-global.20",sigma_5de_0.85:"C:\Users\14304\Desktop\graduate-project\code bag with chinese explaination\output\FFL_mix_0.1_100_100_emnist-letter_convnet\ffgb-d_50_50_1_10.0_0.005_120_0.001_0.0\ti-noise_scale.5-de_0.85-gl20"

https://chatgpt.com/c/671e3285-0c54-8009-9134-e1adb4c98a92
