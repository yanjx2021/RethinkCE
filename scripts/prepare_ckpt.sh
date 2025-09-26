for model_name in "EleutherAI/pythia-160m" "EleutherAI/pythia-410m" "EleutherAI/pythia-1b"
do
    for dataset_name in "wikimedia/wikipedia/20231101.en" "allenai/c4/en" "monology/pile-uncopyrighted/Github"
    do
        for ckpt in "0" "16" "128" "1000" "10000" "100000"
        do
            # change the dir to your local dataset path
            if [[ "$dataset_name" == *"allenai/c4"* ]]; then
                dataset_other_cmd=(--dataset_local_dir ../local_datasets/c4)
            elif [[ "$dataset_name" == *"monology/pile-uncopyrighted"* ]]; then
                dataset_other_cmd=(--dataset_local_dir ../local_datasets/pile-uncopyrighted)
            else
                dataset_other_cmd=()
            fi

            echo "[RUN] Model=$model_name | Dataset=$dataset_name | Ckpt=$ckpt | Extra=${dataset_other_cmd[*]}"

            export HF_HUB_OFFLINE="1"
            export TRANSFORMERS_OFFLINE="1"
            export HF_ENDPOINT=https://hf-mirror.com
            export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # to avoid OOM

            python run_observe.py \
                --model_name $model_name \
                --dataset_name $dataset_name \
                "${dataset_other_cmd[@]}" \
                --batch_size "1" \
                --model_dtype "auto" \
                --total_num 1000 \
                --ckpt $ckpt
        done
    done
done
