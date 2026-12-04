all_models=("iTransformer" "Crossformer" "DLinear" "FEDformer" "FiLM" "Autoformer" "Informer" "Transformer")    # "iTransformer" "Crossformer" "DLinear" "FEDformer" "FiLM" "Autoformer" "Informer" "Transformer"
GPU=0

root_path=./data

seeds=(2025)
datasets=("Agriculture" "Climate" "Economy" "SocialGood" "Traffic") 
current_dir=$(pwd)

prompt_weight=1     # multi: 1, uni: 0
prior_weight=0    # multi: 0.5~, uni: 0
text_emb=12         # 12, 64
nce_weight=0.1     # 0.1, 0.3, 0.5, 1.0
mi_weight=0.2
kl_weight=1

gate_aux_weight=0.5       # off: 0.0
gate_aux_margin=0.15
gate_amplitude=0.8

pred_lengths=(6 8 10 12)        # "Agriculture" "Climate" "Economy" "SocialGood" "Traffic" "Security"
# pred_lengths=(12 24 36 48)      # "Energy" "Health"
# pred_lengths=(48 96 192 336)    # "Environment"

for seed in "${seeds[@]}"
do
    for model_name in "${all_models[@]}"
    do
        for dataset in "${datasets[@]}"
        do
            data_path=${dataset}.csv
            model_id=$(basename ${root_path})

            for pred_len in "${pred_lengths[@]}"
            do
                echo "Running model $model_name with root $root_path, data $data_path, and pred_len $pred_len"
                CUDA_VISIBLE_DEVICES=${GPU} python -u run.py \
                    --task_name long_term_forecast \
                    --is_training 1 \
                    --root_path $root_path \
                    --data_path $data_path \
                    --model_id _${seed}_pl${pred_len}_pw${prior_weight}_nw${nce_weight}_nw${kl_weight}_te${text_emb} \
                    --model $model_name \
                    --data custom \
                    --seq_len 24 \
                    --label_len 12 \
                    --pred_len $pred_len \
                    --text_emb $text_emb \
                    --des Exp \
                    --seed $seed \
                    --prior_weight $prior_weight \
                    --prompt_weight $prompt_weight \
                    --save_name ${dataset}_nw${nce_weight}_pw${prior_weight}_te${text_emb}.csv \
                    --llm_model GPT2 \
                    --huggingface_token NA \
                    --train_epochs 100 \
                    --patience 60 \
                    --nce_weight ${nce_weight} \
                    --mi_weight ${mi_weight} \
                    --kl_weight ${kl_weight} \
                    --save_align_fig \
                    --save_align_every 10 \
                    --batch_size 32 \
                    --fusion_mode add_pred \
                    --gate_aux_weight ${gate_aux_weight} \
                    --gate_aux_margin ${gate_aux_margin} \
                    --gate_amplitude ${gate_amplitude} \
                    --train_corrupt_mode noise \
                    --train_corrupt_frac 0.3 \
                    --train_corrupt_noise_std 1.0 \
                    --dump_text_usefulness \
                    --dump_text_usefulness_split test \
                    --corrupt_text_mode noise \
                    --corrupt_text_frac 0.3 \
                    --corrupt_noise_std 1.0

            done
        done
    done
done