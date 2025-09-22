for model_name in "Qwen/Qwen2.5-0.5B" "Qwen/Qwen2.5-1.5B" "Qwen/Qwen2.5-3B" "Qwen/Qwen2.5-7B" "Qwen/Qwen2.5-14B" "Qwen/Qwen2.5-72B" "EleutherAI/pythia-14m" "EleutherAI/pythia-31m" "EleutherAI/pythia-70m" "EleutherAI/pythia-160m" "EleutherAI/pythia-410m" "EleutherAI/pythia-1.4b" "EleutherAI/pythia-2.8b" "EleutherAI/pythia-6.9b" "distilbert/distilgpt2" "openai-community/openai-gpt" "openai-community/gpt2" "openai-community/gpt2-medium" "openai-community/gpt2-large" "openai-community/gpt2-xl" "facebook/opt-125m" "facebook/opt-350m" "facebook/opt-1.3b" "facebook/opt-2.7b" "facebook/opt-6.7b" "meta-llama/Llama-3.2-1B" "meta-llama/Llama-3.2-3B" "huggyllama/llama-7b" "meta-llama/Meta-Llama-3-8B" "meta-llama/Llama-2-13b-hf" "meta-llama/Llama-2-70b-hf" "mistralai/Mistral-7B-v0.1"
do

for dataset_name in "wikimedia/wikipedia/20231101.en" "allenai/c4/en" "monology/pile-uncopyrighted/Github"
do

if [[ "$model_name" == *"70b"* ]] || [[ "$model_name" == *"72B"* ]]; then
    export CUDA_VISIBLE_DEVICES="0,1,2"
    model_type="4bit"
elif [[ "$model_name" == *"14B"* ]] || [[ "$model_name" == *"13b"* ]]; then
    export CUDA_VISIBLE_DEVICES="0,1"
    model_type="8bit"
elif [[ "$model_name" == *"Llama-2"* ]]; then
    export CUDA_VISIBLE_DEVICES="0"
    model_type="bf16"
else
    export CUDA_VISIBLE_DEVICES="0"
    model_type="auto"
fi

echo "Running $model_name on $dataset_name with $model_type, CUDA=$CUDA_VISIBLE_DEVICES"

export HF_HUB_OFFLINE="1"
export TRANSFORMERS_OFFLINE="1"
export HF_ENDPOINT=https://hf-mirror.com
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True # to avoid OOM
batch_size="1"

python run_observe.py \
--model_name $model_name \
--dataset_name $dataset_name \
--batch_size $batch_size \
--model_dtype $model_type \
--total_num 1000
done
done