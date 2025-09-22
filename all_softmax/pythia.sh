model_name="EleutherAI/pythia-70m"
for dataset in "wikimedia/wikipedia/20231101.en" "allenai/c4/en" 
do
echo $dataset

for revision in "step32000" 
do

export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE="1"
export TRANSFORMERS_OFFLINE="1"
export HF_ENDPOINT=https://hf-mirror.com
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True # to avoid OOM

python observe_score.py \
--model_name $model_name \
--dataset_name $dataset \
--batch_size "1" \
--model_dtype "auto" \
--revision $revision \
--overwrite \
--total_num 1000 
done
done