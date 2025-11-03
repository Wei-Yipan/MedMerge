import torch
import os
import shutil
import argparse
import pdb
from transformers import (
    LlavaNextForConditionalGeneration,
    AutoModelForCausalLM,
    AutoModel,
    AutoModelForVision2Seq,
    Qwen2VLForConditionalGeneration,
)
from huggingface_hub import login
import re
import pdb
import merge_utils
from transformers import AutoTokenizer
import datetime
from os.path import basename, join

MODEL_NAME_MAP = {
    "Asclepius-Llama3-8B": "Asclepius",
    "Bio-Medical-Llama-3-8B": "Bio",
    "JSL-Med-Sft-Llama-3-8B": "JSL",
    "Llama-3-8B-UltraMedical": "Ultra",
    "Llama3-Aloe-8B-Alpha": "Aloe",
    "Llama3-Med42-8B":"Med42",
    "Llama3-OpenBioLLM-8B":"OpenBio",
    "Medical-Llama3-8B": "Medical"
}

extra_files = ["chat_template.json", "preprocessor_config.json", "processor_config.json"]

def remove_model_prefix(state_dict):
    return {
        (k[len("model."):] if k.startswith("model.") else k): v
        for k, v in state_dict.items()
    }

def get_model_name(path):
    return os.path.basename(path.rstrip('/'))

def format_output_dir(output_dir, model1_path, model2_path, alpha, mode, density, alpha2):
    model1_name = get_model_name(model1_path)
    model2_name = get_model_name(model2_path)
    dir_name = f"{model1_name}+{model2_name}_alpha{alpha}_mode-{mode}_density{density}_alpha2{alpha2}"
    return os.path.join(output_dir, dir_name)

def format_output_dir_ours(base_dir, model_path, med_paths, alpha, method_name="L2", name_map=None):

    def short_name(path):
        full_name = basename(path.rstrip("/"))
        return name_map.get(full_name, full_name.split("-")[0]) 

    vlm_short = short_name(model_path)
    meds_short = "+".join([short_name(p) for p in med_paths])

    dir_name = f"{vlm_short}_plus_{meds_short}_a{alpha}_{method_name}"
    return join(base_dir, dir_name)

def extract_layer_number(key):
    """Extract layer number from the key using regex."""
    match = re.search(r'\d+', key)  # Find the first occurrence of one or more digits///
    return int(match.group()) if match else None  # Return the matched number or None


def merge_models(model1_path, model2_path, output_dir, alpha, mode='base', base_layer_num=-1, basemodel_path='base',
                 density=0.2, alpha2=0.2):
    """
    Merges two models based on task-specific weight vectors relative to a base model.

    Args:
        model1_path (str): Path to the first model.
        model2_path (str): Path to the second model.
        output_dir (str): Directory to save the merged model.
        alpha (float): Weighting factor for combining the models.
        mode (str): Merging mode: base, layerswap, ties
        base_layer_num (int): Base layer number, required for layerswap
        basemodel_path (str): Base model, required for ties mode
        density (float): Density required for ties mode
        alpha2 (float): Alpha2 might need for ties mode
    """

    if 'llava' in model1_path:

        model1 = LlavaNextForConditionalGeneration.from_pretrained(
            model1_path,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            # device_map="auto",
            trust_remote_code=True,
        ).language_model

        model2 = AutoModelForCausalLM.from_pretrained(
            model2_path,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            # device_map="auto",
        )

        excluded_keys = {'model.embed_tokens.weight', 'lm_head.weight'}

    elif 'idefics' in model1_path:
        model1 = AutoModelForVision2Seq.from_pretrained(
            model1_path,
            torch_dtype=torch.float16,
        ).model.text_model
        model2 = AutoModelForCausalLM.from_pretrained(
            model2_path,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            use_flash_attention_2=False,
            # device_map=create_other_model_device_map(model2_path)
        ).model
        excluded_keys = {'embed_tokens.weight', 'lm_head.weight'}

    elif 'Qwen' in model1_path:
        model1 = Qwen2VLForConditionalGeneration.from_pretrained(
            model1_path, torch_dtype="auto"
        ).model
        # model1 = Qwen2_5_VLForConditionalGeneration.from_pretrained(model1_path,torch_dtype="auto")
        model2 = AutoModelForCausalLM.from_pretrained(model2_path, torch_dtype="auto").model
        excluded_keys = {'embed_tokens.weight'}

    else:

        model1 = AutoModelForCausalLM.from_pretrained(
            model1_path,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
        )
        torch.cuda.empty_cache()
        model2 = AutoModelForCausalLM.from_pretrained(
            model2_path,
            torch_dtype=torch.float16,
            device_map="auto",
        )
        torch.cuda.empty_cache()
        excluded_keys = {'model.embed_tokens.weight', 'lm_head.weight'}

    state_dict1 = {}
    for name, param in model1.named_parameters():
        state_dict1[name] = param.data.to("cpu")  

    state_dict2 = {}
    for name, param in model2.named_parameters():
        state_dict2[name] = param.data.to("cpu")  


    if mode in ['ties', 'dareties', 'darelinear']:
        excluded_keys.add('embed_tokens.weight')

        print("loading base model...")
        basemodel = AutoModelForCausalLM.from_pretrained(
            basemodel_path,
            torch_dtype=torch.float16,
        )
        torch.cuda.empty_cache()

        if 'llava' not in model1_path:
            basemodel=basemodel.model

        state_dict_base = basemodel.state_dict()

        del basemodel

        state_dict_base = remove_model_prefix(state_dict_base)
        state_dict2 = remove_model_prefix(state_dict2)

        taskvec1 = {
            k: state_dict1[k] - state_dict_base[k]
            for k in state_dict1.keys()
            if k not in excluded_keys
        }

        taskvec2 = {
            k: state_dict2[k] - state_dict_base[k]
            for k in state_dict2.keys()
            if k not in excluded_keys
        }
        del state_dict2

        if alpha2 is not None:
            weights = torch.tensor([alpha, alpha2])
            print(f"Using custom weights: alpha = {alpha}, alpha2 = {alpha2}")
        else:
            weights = torch.tensor([alpha, 1 - alpha])
            print(f"Using default weights: alpha = {alpha}, (1 - alpha) = {1 - alpha}")

        print(f"Using merging mode: {mode}")
        print(f"Merging {len(taskvec1)} keys with density = {density}")

        mixvec = {}
        print(f"Fusing {len(taskvec1)} task vectors with mode = {mode} ...")

        from tqdm import tqdm

        for k in tqdm(taskvec1.keys(), desc="Fusing taskvecs"):
            if mode == 'ties':
                mixvec[k] = merge_utils.ties([taskvec1[k], taskvec2[k]], weights, density)
            elif mode == 'dareties':
                mixvec[k] = merge_utils.dare_ties([taskvec1[k], taskvec2[k]], weights, density)
            elif mode == 'darelinear':
                mixvec[k] = merge_utils.dare_linear([taskvec1[k], taskvec2[k]], weights, density)

        for k, v in mixvec.items():
            state_dict1[k] = state_dict_base[k] + v
    else:
        from tqdm import tqdm
        for layer in tqdm(list(state_dict2.keys())):
            layer_number = extract_layer_number(layer)
            if layer not in excluded_keys:
                if mode == 'layerswap':
                    if layer_number is not None and layer_number <= base_layer_num:
                        state_dict1[layer].copy_(state_dict1[layer])
                    else:
                        state_dict1[layer].copy_(alpha * state_dict1[layer] + (1 - alpha) * state_dict2[layer])
                elif mode == 'base':
                        state_dict1[layer.split("model.", 1)[-1]].copy_(alpha * state_dict1[layer.split("model.", 1)[-1]] + (1 - alpha) * state_dict2[layer])
            else:
                print(layer)
    os.makedirs(output_dir, exist_ok=True)
    output_dir = format_output_dir(output_dir, model1_path, model2_path, alpha, mode, density, alpha2)  

    if 'llava' in model1_path:
        merged_model = LlavaNextForConditionalGeneration.from_pretrained(
            model1_path,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            trust_remote_code=True
        )
        merged_model.language_model.load_state_dict(state_dict1)
    elif 'idefics' in model1_path:
        merged_model = AutoModelForVision2Seq.from_pretrained(
            model1_path,
            torch_dtype=torch.float16
        )
        merged_model.model.text_model.load_state_dict(state_dict1)
    elif 'Qwen' in model1_path:
        merged_model = Qwen2VLForConditionalGeneration.from_pretrained(
            model1_path,
            torch_dtype="auto"
        )
        merged_model.model.load_state_dict(state_dict1)
    else:
        merged_model = AutoModelForCausalLM.from_pretrained(
            model1_path,
            torch_dtype=torch.float16,
            trust_remote_code=True
        )
        merged_model.load_state_dict(state_dict1)

    merged_model.save_pretrained(output_dir)

    try:
        tokenizer = AutoTokenizer.from_pretrained(model1_path, trust_remote_code=True)
        tokenizer.save_pretrained(output_dir)
    except Exception as e:
        print(f"Tokenizer save skipped: {e}")

    llava_model_dir = model1_path  
    for fname in extra_files:
        src_path = os.path.join(llava_model_dir, fname)
        dst_path = os.path.join(output_dir, fname)
        if os.path.exists(src_path):
            try:
                shutil.copyfile(src_path, dst_path)
                print(f"Copied {fname} to {output_dir}")
            except Exception as e:
                print(f"Failed to copy {fname}: {e}")
        else:
            print(f"{fname} not found in {llava_model_dir}, skipping.")


def merge_ours(model_path, med_paths, output_dir, alpha, basemodel_path, excluded_keys, mode="L2base"):
    import numpy as np
    from collections import defaultdict

    if "llava" in model_path.lower():
        model = LlavaNextForConditionalGeneration.from_pretrained(
            model_path, torch_dtype=torch.float16, low_cpu_mem_usage=True,
            device_map="auto", trust_remote_code=True,
        ).language_model
        excluded_keys |= {"model.embed_tokens.weight", "lm_head.weight", "embed_tokens.weight"}

    elif "idefics" in model_path.lower():
        model = AutoModelForVision2Seq.from_pretrained(
            model_path, torch_dtype=torch.float16,
        ).model.text_model
        excluded_keys |= {"embed_tokens.weight", "lm_head.weight"}

    elif "qwen" in model_path.lower():
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_path, torch_dtype="auto"
        ).model
        excluded_keys |= {"embed_tokens.weight"}

    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.float16, device_map="auto",
            trust_remote_code=True
        )
        if hasattr(model, "model"):
            model = model.model
        excluded_keys |= {"model.embed_tokens.weight", "lm_head.weight"}

    state_dict_vlm = {k: v.data.to("cpu") for k, v in model.state_dict().items()}

    state_dict_base = None
    mode_base = mode
    if mode_base in ["L2base"]:
        base_model = AutoModelForCausalLM.from_pretrained(basemodel_path, torch_dtype=torch.float16)
        if hasattr(base_model, "model"):
            base_model = base_model.model
        state_dict_base = {k: v.data.to("cpu") for k, v in base_model.state_dict().items()}
        del base_model

    task_vectors = {}
    state_dict_all_med = {}

    for path in med_paths:
        model_med = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float16)
        if hasattr(model_med, "model"):
            model_med = model_med.model
        state_dict_med = {k: v.data.to("cpu") for k, v in model_med.state_dict().items()}
        del model_med

        state_dict_all_med[path] = state_dict_med
        
        if mode_base in ["L2base"]:
            task_vectors[path] = {
                k: state_dict_med[k] - state_dict_base[k]
                for k in state_dict_med if k in state_dict_base and k not in excluded_keys
            }
        elif mode_base in ["AVG","seq"]:
            pass
        else:
            raise ValueError(f"Unsupported mode: {mode}")

    def compute_lambda_weights(
    task_vectors: dict,
    mode: str,
    state_dict_base=None,
    state_dict_vlm=None,
    excluded_keys=None,
    ):
        import torch
        import torch.nn.functional as F
        mode_base = mode

        def flatten(v): return v.flatten().float()

        def normalize(scores: dict) -> dict:
            total = sum(scores.values()) + 1e-8
            return {k: v / total for k, v in scores.items()}

        def compute_l2(vecs: dict) -> dict:
            return {k: v.norm().item() for k, v in vecs.items()}

        def compute_cosine(vecs: dict, ref: torch.Tensor) -> dict:
            return {
                k: 1 - F.cosine_similarity(v.unsqueeze(0), ref.unsqueeze(0), dim=1).item()
                for k, v in vecs.items()
            }

        if mode_base in ["AVG"]:
            num_tasks = len(state_dict_all_med)
            return {name: 1.0 / num_tasks for name in state_dict_all_med}
        else:
            flat_vectors = {
                name: torch.cat([flatten(v) for v in vec_dict.values()])
                for name, vec_dict in task_vectors.items()
            }

            if mode_base in ["L2base"]:
                scores = compute_l2(flat_vectors)
            else:
                raise ValueError(f"Unsupported mode: {mode_base}")

            return normalize(scores)

    lambda_weights = compute_lambda_weights(
        task_vectors,
        mode,
        state_dict_base=state_dict_base,
        state_dict_vlm=state_dict_vlm,
        excluded_keys=excluded_keys
    )
    print(f"[INFO] Lambda weights ({mode}):")
    print(lambda_weights)

    state_dict_merge = {}
    from tqdm import tqdm

    for k in tqdm(state_dict_vlm.keys(), desc="Merging parameters"):
        if k in excluded_keys or any(k not in sd for sd in state_dict_all_med.values()):
            state_dict_merge[k] = state_dict_vlm[k]
            continue

        if mode in  ["seq"]:
            theta_med_k = state_dict_vlm[k].clone()
            for name in med_paths:
                theta_med_k = (1 - alpha) * state_dict_all_med[name][k] + alpha * theta_med_k

        elif mode.endswith("Layer"):
            theta_med_k = sum(
                lambda_weights[k][name] * state_dict_all_med[name][k]
                for name in med_paths
            )
        else:
            theta_med_k = sum(
                lambda_weights[name] * state_dict_all_med[name][k]
                for name in med_paths
            )

        theta_merge_k = alpha * state_dict_vlm[k] + (1 - alpha) * theta_med_k
        state_dict_merge[k] = theta_merge_k

    os.makedirs(output_dir, exist_ok=True)
    output_dir = format_output_dir_ours(
        base_dir=output_dir,
        model_path=model_path,
        med_paths=med_paths,
        alpha=alpha,
        method_name=mode,
        name_map=MODEL_NAME_MAP
    )

    if 'llava' in model_path:
        merged_model = LlavaNextForConditionalGeneration.from_pretrained(
            model_path, torch_dtype=torch.float16, low_cpu_mem_usage=True, trust_remote_code=True
        )
        merged_model.language_model.load_state_dict(state_dict_merge)
    elif 'idefics' in model_path:
        merged_model = AutoModelForVision2Seq.from_pretrained(model_path, torch_dtype=torch.float16)
        merged_model.model.text_model.load_state_dict(state_dict_merge)
    elif 'Qwen' in model_path:
        merged_model = Qwen2VLForConditionalGeneration.from_pretrained(model_path, torch_dtype="auto")
        merged_model.model.load_state_dict(state_dict_merge)
    else:
        merged_model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float16, trust_remote_code=True)
        merged_model.load_state_dict(state_dict_merge)

    merged_model.save_pretrained(output_dir)

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        tokenizer.save_pretrained(output_dir)
    except Exception as e:
        print(f"Tokenizer save skipped: {e}")

    for fname in extra_files:
        src_path = os.path.join(model_path, fname)
        dst_path = os.path.join(output_dir, fname)
        if os.path.exists(src_path):
            try:
                shutil.copyfile(src_path, dst_path)
                print(f"Copied {fname}")
            except Exception as e:
                print(f"Failed to copy {fname}: {e}")
        else:
            print(f"{fname} not found, skipping.")


def main():
    parser = argparse.ArgumentParser(description="Merge two models based on task-specific deltas from a base model.")
    parser.add_argument("--model1_path", type=str, required=True, help="Path to the first model.")
    parser.add_argument("--model2_path", type=str, required=True, help="Path to the second model.")
    parser.add_argument("--med_paths", type=str, nargs='+', default=[], help="List of Med LLM paths for multi-task merging.")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save the merged model.")
    parser.add_argument("--alpha", type=float, required=True, help="Weighting factor for the merge.")
    parser.add_argument("--mode", type=str, default='base',
                        help="Merging mode: base, layerswap, ties, dareties, darelinear")
    parser.add_argument("--base_layer_num", type=int, default=-1, help="Base layer number, required for layerswap")
    parser.add_argument("--basemodel_path", type=str, default='base', help="Base model, required for ties mode")
    parser.add_argument("--density", type=float, default=0.2, help="Density required for ties mode")
    parser.add_argument("--alpha2", type=float, default=None, help="Alpha2 might need for ties mode")

    args = parser.parse_args()

    if args.med_paths is not None and len(args.med_paths) > 0:
        print("Using multi-LLM merge strategy (merge_ours)...")
        excluded_keys = {'model.embed_tokens.weight', 'lm_head.weight','embed_tokens.weight'}
        merge_ours(args.model1_path, args.med_paths, args.output_dir, args.alpha, args.basemodel_path, excluded_keys,args.mode)

    else:
        merge_models(args.model1_path, args.model2_path, args.output_dir, args.alpha, args.mode, args.base_layer_num,
                    args.basemodel_path, args.density, args.alpha2)

if __name__ == "__main__":
    main()
