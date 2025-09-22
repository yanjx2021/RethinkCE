import os
import sys
import json
import torch
import numpy as np
import argparse
import transformers
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, HqqConfig
from datasets import load_dataset
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn import CrossEntropyLoss
import torch.nn.functional as F


DATA_ID_FIELD = "__RUNNING_ID"

def setup_distributed():
    """
    Initialize distributed training environment.
    """
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ['LOCAL_RANK'])
    else:
        raise EnvironmentError("Distributed environment variables not set.")
    
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend='nccl', init_method='env://')
    return rank, world_size, local_rank


class TextDataset(torch.utils.data.Dataset):
    def __init__(self, data, field_key, random_seed, total_num, remove_ids=None):
        self.data = data
        self.field_key = field_key
        self.ids = list(range(len(data)))
        if random_seed >= 0:
            # shuffle the ids
            rng = np.random.default_rng(random_seed)
            rng.shuffle(self.ids)
            print(f"Shuffled IDs with seed {random_seed}")
        else:
            print("Not shuffling IDs")
        # select the first total_num ids
        self.ids = self.ids[:total_num]
        if remove_ids is not None:
            remove_ids = set(remove_ids)
            self.ids = [i for i in self.ids if i not in remove_ids]
            
    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        _id = self.ids[idx]
        item = self.data[_id]
        assert _id == item[DATA_ID_FIELD], f"ID mismatch: {_id} != {item[DATA_ID_FIELD]}"

        if isinstance(self.field_key, str):
            text = item[self.field_key]
        elif isinstance(self.field_key, list):
            text = '\n'.join((item[key].strip() for key in self.field_key))
        return _id, text
    

def observe(
        model: transformers.PreTrainedModel, 
        tokenizer: transformers.PreTrainedTokenizer, 
        dataloader: torch.utils.data.DataLoader, 
        max_length: int, 
        batch_size: int, 
        saving_threshold: int, 
        output_dir: str, 
        model_name: str, 
        local_rank: int,
        saving_prefix: str = "",
        saving_cnt_start: int = 1,
    ):
    results = []
    id_results = []
    saving_cnt = saving_cnt_start
    print(f"Starting saving count from {saving_cnt_start} with prefix {saving_prefix}")

    if model_name == "THUDM/glm-4-9b":
        lm_head = model.transformer.output_layer
        underlying_model = model.transformer
    elif model_name.startswith("EleutherAI/pythia-"):
        lm_head = model.embed_out
        underlying_model = model.gpt_neox
    elif model_name.startswith("openai-community/gpt2") or model_name.startswith("openai-community/openai-gpt") or model_name.startswith("EleutherAI/gpt-neo") or model_name.startswith("distilbert/distilgpt2") or model_name.startswith("roneneldan/TinyStories-") or model_name.startswith("local_model/GPT2"):
        lm_head = model.lm_head
        underlying_model = model.transformer
    else:
        lm_head = model.lm_head
        underlying_model = model.model
    chunk_size = 10 # map the hiddenstates to logits in chunks

    # Disable gradient computation for inference
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, desc=f"{model_name}", disable=(local_rank not in [-1, 0]))):
            data_ids, data_texts = batch
            # Tokenize the batch
            inputs = tokenizer(data_texts, return_tensors="pt", truncation=True, max_length=max_length, padding=batch_size>1)
            inputs = {k: v.to(next(iter(model.parameters())).device.type) for k, v in inputs.items()}
            
            # Forward pass
            hidden_states = underlying_model(**inputs).last_hidden_state
            
            # check if logits is real number or nan/inf
            if torch.isnan(hidden_states).any() or torch.isinf(hidden_states).any():
                print(f"ERROR: Detected NaN or Inf in hidden_states for model {model_name} for batch {batch_idx} {hidden_states}")
                continue

            input_ids = inputs['input_ids']  # Shape: (batch_size, seq_length)
            input_ids = input_ids.to(hidden_states.device)

            # Vectorized Processing Starts Here
            # Shift input_ids to get next_token_ids
            next_token_ids = input_ids[:, 1:].contiguous()  # Shape: (batch_size, seq_length -1)
            
            # Create a mask for tokens that are not special tokens
            special_ids = torch.tensor(tokenizer.all_special_ids, device=input_ids.device)
            mask = ~torch.isin(next_token_ids, special_ids)
            
            # Get indices of valid tokens
            valid_positions = mask.nonzero(as_tuple=False)  # Shape: (num_valid, 2)
            
            if valid_positions.numel() > 0:
                # Extract batch indices and sequence indices
                batch_indices = valid_positions[:,0]
                seq_indices = valid_positions[:,1]
                
                # Extract the true next token IDs
                true_token_ids = next_token_ids[batch_indices, seq_indices]  # Shape: (num_valid,)

                rank_list = []
                ce_loss_list = []
                probs_list = []
                #########This code saves memory by computing logits from hidden_states in chunks#############
                for i in range(0, seq_indices.size(0), chunk_size):
                    chunk_batch_indices = batch_indices[i:i+chunk_size]
                    chunk_seq_indices = seq_indices[i:i+chunk_size]
                    # hidden_states: B, L, D
                    chunk_hidden_states = hidden_states[chunk_batch_indices, chunk_seq_indices, :]  # Shape: (num_valid, hidden_size)
                    chunk_logits = lm_head(chunk_hidden_states)  # Shape: (num_valid, vocab_size)
                    chunk_probs = F.softmax(chunk_logits, dim=1)  
                    
                    targets = true_token_ids[i:i+chunk_size].to(chunk_logits.device)

                    chunk_true_token_logits = chunk_logits[torch.arange(chunk_logits.size(0), device=chunk_logits.device), targets]  # Shape: (num_valid,)
                    probs = chunk_probs[torch.arange(chunk_probs.size(0), device=chunk_probs.device), true_token_ids[i:i + chunk_size].to(chunk_probs.device)] 
                    probs_list.extend(probs.float().cpu().numpy().tolist())
                    # Count how many logits are greater than the true token's logit
                    chunk_true_rank = (chunk_logits >= chunk_true_token_logits.unsqueeze(1)).sum(dim=1)  # Shape: (num_valid,)
                    rank_list.append(chunk_true_rank)
                    loss_fct = CrossEntropyLoss(reduction='none')
                    loss = loss_fct(chunk_logits, targets)
                    ce_loss_list.extend(loss.float().cpu().numpy().tolist())

                true_rank = torch.cat(rank_list)
                
                # Compute the global sample index
                global_batch_idx = batch_idx * batch_size
                sample_indices = (global_batch_idx + batch_indices).cpu().tolist()  # Convert to list for JSON
                
                # Token positions are j + 1
                token_positions = (seq_indices + 1).cpu().tolist()
                
                # Convert true_rank and true_token_ids to CPU and list
                true_rank = true_rank.cpu().tolist()
                next_token_ids_list = true_token_ids.cpu().tolist()
                
                # Combine all results
                batch_results = [
                    [sample_idx, pos, rank, tok_id, ce, prob]
                    for sample_idx, pos, rank, tok_id, ce, prob in zip(sample_indices, token_positions, true_rank, next_token_ids_list, ce_loss_list, probs_list)
                ]
                
                # Append to the main results list
                results.extend(batch_results)
                id_results.extend(data_ids)

            if len(results) >= saving_threshold or batch_idx == len(dataloader) - 1:
                output_path = os.path.join(output_dir, f"{saving_prefix}_{saving_cnt}.npz")
                np.savez_compressed(output_path, observation=np.array(results), ids=np.array(id_results))
                print(f"Saved {len(results)} results to {saving_prefix}_{saving_cnt}.npz")
                results = []
                id_results = []
                saving_cnt += 1

    assert len(results) == 0, "Results should be empty at the end of the loop"


def load_different_datasets(dataset_name, model_name, dataset_local_dir=None):
    if dataset_name == "bookcorpus/bookcorpus":
        data = load_dataset(dataset_name)['train']
        max_length = 100
        field_key = "text"
    elif dataset_name.startswith("allenai/c4"): # like "allenai/c4/en"
        language = dataset_name.split("/")[-1]
        if language == "en":
            data_files = {"validation": os.path.join(dataset_local_dir, "en/c4-validation.*.json.gz")}
        else:
            data_files={"validation": os.path.join(dataset_local_dir, f"multilingual/c4-{language}-validation.*.json.gz")}
        data = load_dataset(dataset_local_dir, data_files=data_files, split="validation")
        field_key = "text"
        max_length = 2000
    elif dataset_name == "codeparrot/codeparrot-clean-valid":
        data = load_dataset(dataset_name)['train']
        max_length = 6000
        field_key = "content"
    elif dataset_name.startswith("EleutherAI/hendrycks_math"):
        subset = dataset_name.split("/")[-1]
        data = load_dataset("EleutherAI/hendrycks_math", subset, split="test")
        field_key = ["problem", "solution"]
        max_length = 1000
    elif dataset_name.startswith("twang2218/chinese-law-and-regulations"):
        data = load_dataset("twang2218/chinese-law-and-regulations")['train']
        field_key = "content"
        max_length = 10000
    elif dataset_name == "vicgalle/alpaca-gpt4":
        data = load_dataset(dataset_name)['train']
        field_key = ["instruction", "input", "output"]
        max_length = 500
    elif dataset_name.startswith("wikimedia/wikipedia"):
        subset = dataset_name.split("/")[-1]
        data = load_dataset("wikimedia/wikipedia", subset, split="train")
        field_key = ["title", "text"]
        max_length = 5000
    elif dataset_name.startswith("monology/pile-uncopyrighted"):
        subset = dataset_name.split("/")[-1].replace("_", " ")
        max_length_map = {"ArXiv": 10000, "Github": 4000, "PubMed Central": 10000, "StackExchange": 3000, 
                          "Pile-CC": 3000, "USPTO Backgrounds": 3000, "FreeLaw": 10000, 
                          "DM Mathematics": 10000, "PubMed Abstracts": 1000}
        assert subset in max_length_map, f"Unknown subset: {subset}"
        data = load_dataset(dataset_local_dir, split="validation",
                            data_files={"validation": [os.path.join(dataset_local_dir, "test.jsonl.zst"),os.path.join(dataset_local_dir, "val.jsonl.zst")]})
        print(f"Loaded {len(data)} samples from {dataset_name}")
        data = data.filter(lambda x: x['meta']['pile_set_name'] == subset and len(x['text']) > 100)
        print(f"Loaded {len(data)} samples from {subset}")
        field_key = "text"
        max_length = max_length_map[subset]
    elif dataset_name.startswith("HFforLegal/laws"):
        language = dataset_name.split("/")[-1]
        max_length_map = {"fr": 1000}
        data = load_dataset("HFforLegal/laws", language, split="train")
        print("Before filter", len(data))
        data = data.filter(lambda x: x['text'] is not None and len(x['text']) > 10)
        print("After filter", len(data))
        field_key = "text"
        max_length = max_length_map[language]
    elif dataset_name == "roneneldan/TinyStories":
        data = load_dataset(dataset_name)['train']
        max_length = 1000
        field_key = "text"
    elif dataset_name == "cardiffnlp/tweet_eval":
        data = load_dataset(dataset_name)['train']
        max_length = 1000
        field_key = "text"
    elif dataset_name == "eloukas/edgar-corpus":
        data = load_dataset(dataset_name, "year_2020",split="train")
        max_length = 1000
        field_key = "section_1A"
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    # for each item, assign a unique id ranging from 0 to len(data)-1
    data = data.add_column(DATA_ID_FIELD, list(range(len(data))))
    return data, field_key, max_length

def load_model(
        model_name, 
        model_dtype, 
        device_map_auto, 
        device,
        ckpt = None,
    ):
    # Initialize tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    # check if pad_token is not set, set it to eos_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token  # Ensure pad token is set
        print(f"Set pad_token to eos_token: {tokenizer.eos_token}")

    kwargs = {
        "pretrained_model_name_or_path": model_name,
        "trust_remote_code": True,
    }
    #### Deal with different model types ####
    if model_dtype == "auto":
        kwargs["torch_dtype"] = "auto"
    elif model_dtype == "bf16":
        kwargs["torch_dtype"] = torch.bfloat16
    elif model_dtype == "fp32":
        kwargs["torch_dtype"] = torch.float32
    elif model_dtype == "fp16":
        kwargs["torch_dtype"] = torch.float16
    elif model_dtype == "8bit":
        quantization_config = BitsAndBytesConfig(
            load_in_8bit=True,
        )   
        kwargs["quantization_config"] = quantization_config
        kwargs["torch_dtype"] = "auto"
    elif model_dtype == "4bit" or model_dtype == "4bitDouble":
        if model_name in ["huggyllama/llama-65b", "meta-llama/Llama-2-70b-hf"]:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit = True,
                bnb_4bit_use_double_quant = (model_dtype == "4bitDouble"),
                bnb_4bit_compute_dtype=torch.float16,
            ) 
        else:
             quantization_config = BitsAndBytesConfig(
                 load_in_4bit = True,
                 bnb_4bit_use_double_quant = (model_dtype == "4bitDouble"),
             )   
        kwargs["quantization_config"] = quantization_config
        kwargs["torch_dtype"] = "auto"
    elif model_dtype == "3bit":
        quantization_config = HqqConfig(nbits=3, group_size=64, axis=1)
        kwargs["quantization_config"] = quantization_config
        kwargs["torch_dtype"] = torch.bfloat16
    elif model_dtype == "2bit":
        quantization_config = HqqConfig(nbits=2, group_size=16, axis=1)
        kwargs["quantization_config"] = quantization_config
        kwargs["torch_dtype"] = torch.bfloat16
    elif model_dtype == "1bit":
        quantization_config = HqqConfig(nbits=1, group_size=16, axis=1)
        kwargs["quantization_config"] = quantization_config
        kwargs["torch_dtype"] = torch.bfloat16
    else:
        raise ValueError(f"Unknown model_dtype: {model_dtype}")

    if device_map_auto: kwargs["device_map"] = "auto"
    print(f"Loading Model Kwarg: {kwargs}")

    if ckpt is not None:
        print(f"Loading checkpoint {ckpt} for model {model_name}")
        kwargs["revision"] = f"step{ckpt}"
    
    model = AutoModelForCausalLM.from_pretrained(**kwargs)
    if not device_map_auto and "quantization_config" not in kwargs: model = model.to(device)
    model.eval()
    return model, tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True, help="Model name")
    parser.add_argument("--dataset_name", type=str, required=True, help="Dataset name")
    parser.add_argument("--model_local_dir", type=str, default=None, help="Local directory for model files")
    parser.add_argument("--dataset_local_dir", type=str, default=None, help="Local directory for dataset files")
    parser.add_argument("--batch_size", type=int, default=20, help="Batch size")
    parser.add_argument("--total_num", type=int, default=1000, help="Total number of samples to process")
    parser.add_argument("--saving_threshold", type=int, default=1000000, help="Number of samples to save to disk")
    parser.add_argument("--num_workers", type=int, default=1, help="Number of workers for DataLoader")
    parser.add_argument("--device_map_auto", action="store_true", help="Use device_map='auto' for model initialization")
    parser.add_argument("--model_dtype", type=str, default="bfloat16", help="Model dtype", choices=["bf16", "fp32", "fp16", "8bit", "4bit", "3bit","2bit","1bit","auto", "4bitDouble"])
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing files")
    parser.add_argument("--ckpt", type=str, default=None, help="Ckpt for loading")
    args = parser.parse_args()

    # check whether it is distributed or not
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        # Setup distributed environment
        rank, world_size, local_rank = setup_distributed()
        device = torch.device(f'cuda:{local_rank}')
    else:
        rank = -1
        world_size = 1
        local_rank = -1
        device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    model_name = args.model_name # "openai-community/gpt2-large"
    dataset_name = args.dataset_name  # "bookcorpus/bookcorpus"

    data, field_key, max_length = load_different_datasets(dataset_name, model_name, args.dataset_local_dir)

    print(f"Rank {rank}: Loaded {len(data)} samples from {dataset_name}")
    print(f"Set max_length to {max_length}")
    
    output_dir = f"./data/language_modeling/{dataset_name}/{model_name}/{args.model_dtype}/observation"

    if args.ckpt is not None:
        output_dir = os.path.join(output_dir, f"step{args.ckpt}")

    # Parameters
    batch_size = args.batch_size
    total_num = args.total_num
    saving_threshold = args.saving_threshold
    
    # Sample sentences
    if total_num is None or total_num > len(data):
        total_num = len(data)

    saving_prefix = f"inference_results_{local_rank}"
    saving_cnt_start = 1

    if os.path.exists(output_dir) and os.listdir(output_dir) and not args.overwrite:
        remove_ids = sum([
            np.load(f"{output_dir}/{filename}")['ids'].tolist()
            for filename in os.listdir(output_dir)
            if filename.endswith(".npz")
        ], [])
        print(f"Removing {len(remove_ids)} existing samples from {output_dir}")
        # get the saving_cnt_start to avoid overwriting existing files
        saving_cnt_start = len([filename for filename in os.listdir(output_dir) if filename.startswith(saving_prefix)]) + 1
    else:
        if args.overwrite and os.path.exists(output_dir) and os.listdir(output_dir):
            print(f"Overwriting existing files in {output_dir} and do not remove existing samples")
        else:
            print(f"No existing files in {output_dir}")
        remove_ids = None

    dataset = TextDataset(data, field_key, random_seed=42, total_num=total_num, remove_ids=remove_ids)
    
    if len(dataset) == 0:
        print(f"No samples left after filtering")
        return

    if local_rank == -1:
        # Create DataLoader
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    else:
        # Create DistributedSampler and DataLoader
        # Wrap model with DistributedDataParallel
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=False)
        dataloader = DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=args.num_workers, pin_memory=True)
    
    model, tokenizer = load_model(
        model_name = model_name if args.model_local_dir is None else args.model_local_dir, 
        model_dtype = args.model_dtype, 
        device_map_auto = args.device_map_auto, 
        device = device,
        ckpt= args.ckpt,
    )

    if tokenizer.model_max_length < max_length:
        max_length = tokenizer.model_max_length
        args.max_length = max_length
        print(f"Set max_length to {max_length} due to tokenizer limitation")
    
    if model_name.startswith("facebook/opt-") and max_length > 2048:
        max_length = 2048
        args.max_length = max_length
        print(f"Set max_length to {max_length} due to OPT limitation")

    os.makedirs(output_dir, exist_ok=True)

    print(args)

    observe(
        model = model,
        tokenizer = tokenizer,
        dataloader = dataloader,
        max_length = max_length,
        batch_size = batch_size,
        saving_threshold = saving_threshold,
        output_dir = output_dir,
        model_name = model_name,
        local_rank = local_rank,
        saving_prefix = saving_prefix,
        saving_cnt_start = saving_cnt_start,
    )


if __name__ == "__main__":
    main()


