# python -u data_gen/normal_generation.py \
#   --config configs/sim_LTA.yaml \
#   --output_root data/simulate/L-TOWN-A/normal/dataset_v1 \
#   --n_windows 200

# python -u data_gen/leak_generation.py \
#   --config configs/sim_LTA.yaml \
#   --output_root data/simulate/L-TOWN-A/leakage/test_v2 \
#   --seed 3407 \
#   --pipe_sample_ratio 1 \
#   --abrupt_per_pipe 1 --incipient_per_pipe 0 \
#   --no_leak_ratio 1 --no_leak_max 1 \
#   --pre_list 6h --post_list 24h --tiers 0.008,0.008 \
#   --fixed_start_datetime "2018-01-02 00:00:00"

# python -u data_gen/test_pair_generation.py \
#   --config configs/sim_LTA.yaml \
#   --output_root data/simulate/L-TOWN-A/leakage/pair_p395_p48 \
#   --seed 123 \
#   --pipe_a p395 --pipe_b p48 \
#   --num_groups 200 \
#   --tier_mode balanced \
#   --overwrite 

# python -u data_gen/test_oracle_generation.py \
#   --config configs/sim_LTA.yaml \
#   --output_root data/simulate/L-TOWN-A/leakage/oracle_v2 \
#   --seed 102 \
#   --pipe_sample_ratio 1 --abrupt_per_pipe 48 \
#   --pre_list 6h --post_list 24h \
#   --tier_mode balanced --num_workers 16

# python -u models/train_predictor.py \
#   --normal_root data/simulate/L-TOWN-A/normal/dataset_v1 \
#   --out_dir results/L-TOWN-A \
#   --arch tcn \
#   --epochs 8 \
#   --steps_per_epoch 100000 \
#   --val_steps 8000 \
#   --test_steps 8000

# python -u -m models.train_detector \
#   --leak_root data/simulate/L-TOWN-A/leakage/dataset_v1 \
#   --inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
#   --predictor_ckpt results/L-TOWN-A/predictor_best.ckpt \
#   --out_dir results/L-TOWN-A \
#   --epochs 8 \
#   --steps_per_epoch 100000 \
#   --batch_size 256 \
#   --log_every 1000 \
#   --topk 5

# python -u eval/event_evaluator.py \
#   --dataset_root data/simulate/L-TOWN-A/leakage/test_v1 \
#   --inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
#   --predictor_ckpt results/L-TOWN-A/predictor_best.ckpt \
#   --detector_ckpt results/L-TOWN-A/detector_best.ckpt \
#   --l_pred_hours 3 --l_det_hours 3 --step_minutes 5 \
#   --include_noleak --max_leak_scens -1 --max_noleak_scens -1
# #   --out_dir data/temp \

# python results/viz_detector.py \
#   --inp data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
#   --leak_root data/simulate/L-TOWN-A/leakage/test_v1 \
#   --predictor_ckpt results/L-TOWN-A/predictor_best.ckpt \
#   --detector_ckpt results/L-TOWN-A/detector_best_layer2.ckpt \
#   --dt_gnn_layers 2

# python -u -m models.train_detector \
#   --leak_root data/simulate/L-TOWN-A/leakage/dataset_v1 \
#   --inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
#   --predictor_ckpt results/L-TOWN-A/predictor_best.ckpt \
#   --out_dir results/L-TOWN-A \
#   --epochs 10 \
#   --steps_per_epoch 100000 \
#   --batch_size 256 \
#   --dt_input_mode residual \
#   --seed 432 --quiet


# python -u experiments/test_ambiguity.py \
#   --data_root data/simulate/L-TOWN-A/leakage/pair_p395_p42 \
#   --group_mode unmatched \
#   --num_groups 200 --train_groups 36 --val_groups 50 --test_groups 100 \
#   --offset_strategy random --samples_per_group 50 \
#   --feature_mode point --seed 101

# python -u -m models.test_classify \
# 	--data_root data/simulate/L-TOWN-A/leakage/oracle_v2 \
# 	--predictor_ckpt results/L-TOWN-A/predictor_best.ckpt \
#   --pipe_a p395 --pipe_b p42 \
#   --residual_source predictor --oracle_sensor_source gt \
#   --train_scenes_per_pipe 36 \
#   --n_offsets 10 --C 100 --seed 101

echo ==============================baseline==============================
python -u -m models.test_localize \
	--data_root data/simulate/L-TOWN-A/leakage/oracle_v2 \
	--predictor_ckpt results/L-TOWN-A/predictor_best.ckpt \
	--inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
	--residual_sources oracle \
  --train_scene_count 36 --val_scene_count 6 --test_scene_count 6 \
  --epochs 10 --train_scenes_per_pipe 24 --train_samples_per_scene 30 \
  --eval_stride 16 --test_stride 8 \
  --rank_loss_warmup 1 --grad_clip_warmup 1 --grad_clip_max_norm 5.0 \
  --quiet  --dt_version v2 --seed 101
python -u -m models.test_localize \
	--data_root data/simulate/L-TOWN-A/leakage/oracle_v2 \
	--predictor_ckpt results/L-TOWN-A/predictor_best.ckpt \
	--inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
	--residual_sources oracle \
  --train_scene_count 36 --val_scene_count 6 --test_scene_count 6 \
  --epochs 10 --train_scenes_per_pipe 24 --train_samples_per_scene 30 \
  --eval_stride 16 --test_stride 8 \
  --rank_loss_warmup 1 --grad_clip_warmup 1 --grad_clip_max_norm 5.0 \
  --quiet  --dt_version v2 --seed 101

echo ==============================rank_weight:0==============================
python -u -m models.test_localize \
	--data_root data/simulate/L-TOWN-A/leakage/oracle_v2 \
	--predictor_ckpt results/L-TOWN-A/predictor_best.ckpt \
	--inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
	--residual_sources oracle \
  --train_scene_count 36 --val_scene_count 6 --test_scene_count 6 \
  --epochs 10 --train_scenes_per_pipe 24 --train_samples_per_scene 30 \
  --eval_stride 16 --test_stride 8 \
  --rank_loss_warmup 1 --grad_clip_warmup 1 --grad_clip_max_norm 5.0 \
  --rank_loss_weight 0.0 \
  --quiet  --dt_version v2 --seed 101
python -u -m models.test_localize \
	--data_root data/simulate/L-TOWN-A/leakage/oracle_v2 \
	--predictor_ckpt results/L-TOWN-A/predictor_best.ckpt \
	--inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
	--residual_sources oracle \
  --train_scene_count 36 --val_scene_count 6 --test_scene_count 6 \
  --epochs 10 --train_scenes_per_pipe 24 --train_samples_per_scene 30 \
  --eval_stride 16 --test_stride 8 \
  --rank_loss_warmup 1 --grad_clip_warmup 1 --grad_clip_max_norm 5.0 \
  --rank_loss_weight 0.0 \
  --quiet  --dt_version v2 --seed 101

echo ==============================rank_weight:0.1==============================
python -u -m models.test_localize \
	--data_root data/simulate/L-TOWN-A/leakage/oracle_v2 \
	--predictor_ckpt results/L-TOWN-A/predictor_best.ckpt \
	--inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
	--residual_sources oracle \
  --train_scene_count 36 --val_scene_count 6 --test_scene_count 6 \
  --epochs 10 --train_scenes_per_pipe 24 --train_samples_per_scene 30 \
  --eval_stride 16 --test_stride 8 \
  --rank_loss_warmup 1 --grad_clip_warmup 1 --grad_clip_max_norm 5.0 \
  --rank_loss_weight 0.1 \
  --quiet  --dt_version v2 --seed 101
python -u -m models.test_localize \
	--data_root data/simulate/L-TOWN-A/leakage/oracle_v2 \
	--predictor_ckpt results/L-TOWN-A/predictor_best.ckpt \
	--inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
	--residual_sources oracle \
  --train_scene_count 36 --val_scene_count 6 --test_scene_count 6 \
  --epochs 10 --train_scenes_per_pipe 24 --train_samples_per_scene 30 \
  --eval_stride 16 --test_stride 8 \
  --rank_loss_warmup 1 --grad_clip_warmup 1 --grad_clip_max_norm 5.0 \
  --rank_loss_weight 0.1 \
  --quiet  --dt_version v2 --seed 101

echo ==============================rank_weight:0.4==============================
python -u -m models.test_localize \
	--data_root data/simulate/L-TOWN-A/leakage/oracle_v2 \
	--predictor_ckpt results/L-TOWN-A/predictor_best.ckpt \
	--inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
	--residual_sources oracle \
  --train_scene_count 36 --val_scene_count 6 --test_scene_count 6 \
  --epochs 10 --train_scenes_per_pipe 24 --train_samples_per_scene 30 \
  --eval_stride 16 --test_stride 8 \
  --rank_loss_warmup 1 --grad_clip_warmup 1 --grad_clip_max_norm 5.0 \
  --rank_loss_weight 0.4 \
  --quiet  --dt_version v2 --seed 101
python -u -m models.test_localize \
	--data_root data/simulate/L-TOWN-A/leakage/oracle_v2 \
	--predictor_ckpt results/L-TOWN-A/predictor_best.ckpt \
	--inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
	--residual_sources oracle \
  --train_scene_count 36 --val_scene_count 6 --test_scene_count 6 \
  --epochs 10 --train_scenes_per_pipe 24 --train_samples_per_scene 30 \
  --eval_stride 16 --test_stride 8 \
  --rank_loss_warmup 1 --grad_clip_warmup 1 --grad_clip_max_norm 5.0 \
  --rank_loss_weight 0.4 \
  --quiet  --dt_version v2 --seed 101

echo ==============================rank_margin:0.3==============================
python -u -m models.test_localize \
	--data_root data/simulate/L-TOWN-A/leakage/oracle_v2 \
	--predictor_ckpt results/L-TOWN-A/predictor_best.ckpt \
	--inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
	--residual_sources oracle \
  --train_scene_count 36 --val_scene_count 6 --test_scene_count 6 \
  --epochs 10 --train_scenes_per_pipe 24 --train_samples_per_scene 30 \
  --eval_stride 16 --test_stride 8 \
  --rank_loss_warmup 1 --grad_clip_warmup 1 --grad_clip_max_norm 5.0 \
  --rank_loss_margin 0.3 \
  --quiet  --dt_version v2 --seed 101
python -u -m models.test_localize \
	--data_root data/simulate/L-TOWN-A/leakage/oracle_v2 \
	--predictor_ckpt results/L-TOWN-A/predictor_best.ckpt \
	--inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
	--residual_sources oracle \
  --train_scene_count 36 --val_scene_count 6 --test_scene_count 6 \
  --epochs 10 --train_scenes_per_pipe 24 --train_samples_per_scene 30 \
  --eval_stride 16 --test_stride 8 \
  --rank_loss_warmup 1 --grad_clip_warmup 1 --grad_clip_max_norm 5.0 \
  --rank_loss_margin 0.3 \
  --quiet  --dt_version v2 --seed 101

echo ==============================rank_margin:0.7==============================
python -u -m models.test_localize \
	--data_root data/simulate/L-TOWN-A/leakage/oracle_v2 \
	--predictor_ckpt results/L-TOWN-A/predictor_best.ckpt \
	--inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
	--residual_sources oracle \
  --train_scene_count 36 --val_scene_count 6 --test_scene_count 6 \
  --epochs 10 --train_scenes_per_pipe 24 --train_samples_per_scene 30 \
  --eval_stride 16 --test_stride 8 \
  --rank_loss_warmup 1 --grad_clip_warmup 1 --grad_clip_max_norm 5.0 \
  --rank_loss_margin 0.7 \
  --quiet  --dt_version v2 --seed 101
python -u -m models.test_localize \
	--data_root data/simulate/L-TOWN-A/leakage/oracle_v2 \
	--predictor_ckpt results/L-TOWN-A/predictor_best.ckpt \
	--inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
	--residual_sources oracle \
  --train_scene_count 36 --val_scene_count 6 --test_scene_count 6 \
  --epochs 10 --train_scenes_per_pipe 24 --train_samples_per_scene 30 \
  --eval_stride 16 --test_stride 8 \
  --rank_loss_warmup 1 --grad_clip_warmup 1 --grad_clip_max_norm 5.0 \
  --rank_loss_margin 0.7 \
  --quiet  --dt_version v2 --seed 101

echo ==============================topk:10==============================
python -u -m models.test_localize \
	--data_root data/simulate/L-TOWN-A/leakage/oracle_v2 \
	--predictor_ckpt results/L-TOWN-A/predictor_best.ckpt \
	--inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
	--residual_sources oracle \
  --train_scene_count 36 --val_scene_count 6 --test_scene_count 6 \
  --epochs 10 --train_scenes_per_pipe 24 --train_samples_per_scene 30 \
  --eval_stride 16 --test_stride 8 \
  --rank_loss_warmup 1 --grad_clip_warmup 1 --grad_clip_max_norm 5.0 \
  --rank_loss_topk 10 \
  --quiet  --dt_version v2 --seed 101
python -u -m models.test_localize \
	--data_root data/simulate/L-TOWN-A/leakage/oracle_v2 \
	--predictor_ckpt results/L-TOWN-A/predictor_best.ckpt \
	--inp_path data/raw/L-TOWN-A/L-TOWN_AreaA.inp \
	--residual_sources oracle \
  --train_scene_count 36 --val_scene_count 6 --test_scene_count 6 \
  --epochs 10 --train_scenes_per_pipe 24 --train_samples_per_scene 30 \
  --eval_stride 16 --test_stride 8 \
  --rank_loss_warmup 1 --grad_clip_warmup 1 --grad_clip_max_norm 5.0 \
  --rank_loss_topk 10 \
  --quiet  --dt_version v2 --seed 101

