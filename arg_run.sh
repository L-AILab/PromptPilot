CUDA_VISIBLE_DEVICES=0 python arg_game_multi.py \
  --data /path/to/dataset \
  --dataset <dataset_name> \
  --ckpt vitb \
  --output /path/to/results/<dataset_name>_each_use_SAM_B \
  --ref_idx 0 \
  --use_bidirectional True \
  --use_scheduler True \
  --model_type each_use \
  --image_size 560 \
