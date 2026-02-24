import argparse
import datetime
import os
from tqdm import tqdm
import json
import re
import string
import unicodedata
import numpy as np
import torch

#from rouge import Rouge
#import nltk
#from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

def normalize_answer(s: str) -> str:
    """Lowercase, remove punctuation/articles/extra whitespace."""
    s = unicodedata.normalize("NFD", s)

    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))

def get_tokens(s: str):
    return normalize_answer(s).split()

def compute_exact(gold: str, pred: str) -> int:
    return int(normalize_answer(gold) == normalize_answer(pred))

def compute_prf1(gold: str, pred: str):
    """Return precision, recall, f1 for one pair (SQuAD-style token overlap)."""
    gold_toks = get_tokens(gold)
    pred_toks = get_tokens(pred)
    common = set(gold_toks) & set(pred_toks)
    num_same = sum(min(gold_toks.count(tok), pred_toks.count(tok)) for tok in common)

    if num_same == 0:
        return 0.0, 0.0, 0.0

    precision = num_same / len(pred_toks)
    recall = num_same / len(gold_toks)
    f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1

def CQA_evaluate(golds, predictions):
    """
    golds: list of gold answers (one per sample, string)
    predictions: list of predicted answers (one per sample, string)
    """
    ems, precisions, recalls, f1s = [], [], [], []

    for gold, pred in zip(golds, predictions):
        ems.append(compute_exact(gold, pred))
        p, r, f1 = compute_prf1(gold, pred)
        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)

    em = np.mean(ems)
    p = np.mean(precisions)
    r = np.mean(recalls)
    f1 = np.mean(f1s)

    return {
        "EM": em,
        #"Precision": p,
        #"Recall": r,
        "F1": f1
    }, precisions, recalls, f1s


def bleu_score(reference,candidate):

    reference = reference.split()
    candidate = candidate.split()

    score = sentence_bleu([reference], candidate, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=SmoothingFunction().method1)

    return score

def extract_picture_numbers(text):
    # pattern = r'\[Picture (\d+)\]'
    pattern = r'\[Image (\d+)\]'

    numbers = re.findall(pattern, text)

    if not numbers:
        # pattern = r'\[Picture(\d+)\]'
        pattern = r'\[Image(\d+)\]'
        numbers = re.findall(pattern, text)
        if not numbers:
            return [0]
        return [int(number) for number in numbers]

    return [int(number) for number in numbers]


def show_score(results):
    rouge = Rouge()

    rl,pic_count,bleu = 0,0,0
    for sample in results:
        response = sample['prediction']
        pic_chose = extract_picture_numbers(response)
        truth_fig_idx = sample['truth_fig_idx']
        answer = sample['gt']

        if len(pic_chose) == 1 and pic_chose[0] == (int(truth_fig_idx) + 1):
            pic_count += 1

        try:
            scores = rouge.get_scores(response, answer)
            rl += scores[0]['rouge-l']['f']
            bleu += bleu_score(answer,response)
        except:
            pass

    print('ROUGE-L:',rl/len(results))
    print('BLEU:',bleu/len(results))
    print('Picture acc:',pic_count/len(results))

    return rl/len(results), bleu/len(results), pic_count/len(results)

class VLMInference:
    def __init__(self, model, model_name_of_path: str, use_vllm=False, sampling_params=None, generate_kwargs={}) -> None:
        """
        Initialize the VLM with given configurations.
        Load the model, processor, tokenizer, etc.
        """
        self.sampling_params = sampling_params
        self.model = None
        if 'phi' in model_name_of_path.lower():
            from vlm.phi import PhiVision
            print("Loading PhiVision model...")
            self.model = PhiVision(model_path=model_name_of_path)
        elif 'internvl' in model_name_of_path.lower():
            from vlm.internvl import InternVL
            print("Loading InternVL model...")
            if use_vllm:
                self.model = InternVL(model=model, model_path=model_name_of_path, use_vllm=use_vllm)
            else:
                self.model = InternVL(model_path=model_name_of_path, use_vllm=use_vllm)
        elif 'idefics' in model_name_of_path.lower():
            from vlm.idefics2 import Idefics2
            print("Loading Idefics2 model...")
            self.model = Idefics2(model_path=model_name_of_path, interleaved_visuals=True)
        elif 'kimi' in model_name_of_path.lower():
            from vlm.kimi_vl import KimiVL
            print("Loading KimiVL model...")
            if use_vllm:
                self.model = KimiVL(model=model, model_path=model_name_of_path, use_vllm=use_vllm, interleaved_visuals=True)
            else:
                self.model = KimiVL(model_path=model_name_of_path, use_vllm=use_vllm, interleaved_visuals=True)
        elif 'llama' in model_name_of_path.lower():
            from vlm.llama_vision import LlamaVision
            print("Loading LlamaVision model...")
            if use_vllm:
                self.model = LlamaVision(model=model, model_path=model_name_of_path, use_vllm=use_vllm, interleaved_visuals=True)
            else:
                self.model = LlamaVision(model_path=model_name_of_path, use_vllm=use_vllm, interleaved_visuals=True)
        elif 'qwen2.5-vl' in model_name_of_path.lower():
            from vlm.qwen2_5_vl import Qwen2_5_VL
            print("Loading Qwen2.5-VL model...")
            if use_vllm:
                self.model = Qwen2_5_VL(model=model, model_path=model_name_of_path, use_vllm=use_vllm, interleaved_visuals=True)
            else:
                self.model = Qwen2_5_VL(model_path=model_name_of_path, use_vllm=use_vllm, interleaved_visuals=True)
        elif 'llava-onevision' in model_name_of_path.lower():
            from vlm.llava_onevision import LLaVAOneVision
            print("Loading LLaVA-OneVision model...")
            if use_vllm:
                self.model = LLaVAOneVision(model=model, model_path=model_name_of_path, use_vllm=use_vllm, interleaved_visuals=True)
            else:
                self.model = LLaVAOneVision(model_path=model_name_of_path, use_vllm=use_vllm, interleaved_visuals=True)

        self.generate_kwargs = generate_kwargs

    def generate(self, prepared_input):
        """
        Run inference and return the model's output.
        """
        if self.sampling_params is not None:
            output = self.model(prepared_input, sampling_params=self.sampling_params, generate_kwargs=self.generate_kwargs)
        else:
            output = self.model(prepared_input, generate_kwargs=self.generate_kwargs)
        return output


class BenchmarkEvaluator:
    def __init__(self, benchmark_name: str, language: str, model_name_of_path: str, output_path: str, use_cot: bool, vlm: VLMInference, use_crux_model: bool=False, resume: bool=True) -> None:
        """
        Initialize benchmark dataset and config.
        """
        self.benchmark_name = benchmark_name
        self.vlm = vlm
        self.use_cot = use_cot  # Assuming we want to use CoT for all benchmarks here
        self.resume = resume
        if use_cot:
            prompt_type = "cot"
        else:
            prompt_type = "direct"
        if benchmark_name == "FCMR":
            from benchmark.fcmr import FCMR
            self.dataset = FCMR(use_cot=use_cot)
        if benchmark_name == "MMCR":
            from benchmark.mmcr import MMCR
            print("Currently only supports MMCR with use_original_format=False and image_in_front=True")
            self.dataset = MMCR(use_original_format=False, image_in_front=True)
        if benchmark_name == "CRUX":
            from benchmark.crux import CRUX
            self.dataset = CRUX(use_cot=self.use_cot, language=language)
        if benchmark_name == "VEGA":
            from benchmark.vega import VEGA
            self.dataset = VEGA()

        self.output_path = output_path

    def get_processed_ids(self):
        """Load IDs of already processed samples from the output file."""
        processed_ids = set()
        if self.resume and os.path.exists(self.output_path):
            print(f"📂 Loading checkpoint from: {self.output_path}")
            try:
                with open(self.output_path, 'r') as f:
                    for line in f:
                        if line.strip():
                            data = json.loads(line)
                            if 'id' in data:
                                processed_ids.add(data['id'])
                print(f"✅ Found {len(processed_ids)} already processed samples")
            except Exception as e:
                print(f"⚠️  Warning: Could not load checkpoint: {e}")
        return processed_ids

    def load_existing_results(self):
        """Load already processed results from the output file for scoring."""
        existing_results = []
        if self.resume and os.path.exists(self.output_path):
            try:
                with open(self.output_path, 'r') as f:
                    for line in f:
                        if line.strip():
                            data = json.loads(line)
                            # Extract the fields needed for scoring based on benchmark type
                            if self.benchmark_name == "CRUX":
                                result = {
                                    "split": data.get("split"),
                                    "question": data.get("question"),
                                    "image_to_find": data.get("image_to_find"),
                                    "prediction": data.get("parsed_prediction", ""),
                                    "gt": data.get("gt", "")
                                }
                                existing_results.append(result)
                            elif self.benchmark_name == "FCMR":
                                result = {
                                    "split": data.get("split"),
                                    "anchor_num": data.get("anchor_num"),
                                    "prediction": data.get("parsed_prediction", ""),
                                    "gt": data.get("gt", "")
                                }
                                existing_results.append(result)
                            elif self.benchmark_name == "VEGA":
                                result = {
                                    "split": data.get("split"),
                                    "id": data.get("id"),
                                    "truth_fig_idx": data.get("truth_fig_idx"),
                                    "prediction": data.get("prediction", ""),
                                    "gt": data.get("gt", "")
                                }
                                existing_results.append(result)
                            # MMCR has different structure, handle separately if needed
                print(f"✅ Loaded {len(existing_results)} existing results for scoring")
            except Exception as e:
                print(f"⚠️  Warning: Could not load existing results: {e}")
        return existing_results

    def prepare_input(self, image_text_sequence, images, texts):
        """
        Prepare inputs for the model.
        Args:
            image_text_sequence: List of items either 'image' or 'text' indicating the sequence.
            images: List of image paths or URLs.
            texts: List of text strings.
        Returns:
            Prepared input suitable for model inference.
        """
        prepared_input = []
        image_counter, text_counter = 0, 0
        for i, item in enumerate(image_text_sequence):
            if item == 'image':
                prepared_input.append({'type': 'image', 'content': images[image_counter]})
                image_counter += 1
            elif item == 'text':
                if i >0 and image_text_sequence[i-1] == 'text':
                    prepared_input[-1]['content'] += "\n" + texts[text_counter]
                else:
                    prepared_input.append({'type': 'text', 'content': texts[text_counter]})
                text_counter += 1
        return prepared_input

    def evaluate(self):
        """
        Run evaluation loop:
        - Prepare inputs for model
        - Generate predictions
        - Collect ground truth and predictions
        """
        if self.benchmark_name == "FCMR":
            dataset_splits = self.dataset.get_samples_by_split()
            results = []
            for split, data in dataset_splits.items():
                print(f"Evaluating {split} split with {len(data)} samples for {self.benchmark_name}")
                for item in tqdm(data, total=len(data)):
                    image_text_sequence = item["image_text_sequence"]
                    images = item["images"]
                    texts = item["texts"]
                    gt = item["gt"]
                    anchor_num = item["anchor_num"]

                    prepared_input = self.prepare_input(image_text_sequence, images, texts)
                    prediction = self.vlm.generate(prepared_input)
                    results.append({
                        "split": split,
                        "anchor_num": anchor_num,
                        "prediction": prediction.split("Answer:")[-1].strip(),
                        "gt": gt
                    })
                    result = {
                        "split": split,
                        "anchor_num": anchor_num,
                        "original_prediction": prediction,
                        "parsed_prediction": prediction.split("Answer:")[-1].strip(),
                        "gt": gt
                    }
                    with open(self.output_path, 'a') as f:
                        f.write(json.dumps(result) + "\n")

        elif self.benchmark_name == "MMCR":
            samples = self.dataset.get_samples_circular_eval()
            results = {}
            print(f"Evaluating {len(samples)} unique papers for {self.benchmark_name}")
            for base_index, items in tqdm(samples.items(), total=len(samples)):
                results[base_index] = []
                for item in items:
                    image_text_sequence = item["image_text_sequence"]
                    images = item["images"]
                    texts = item["texts"]
                    gt = item["gt"]
                    index = item["index"]

                    prepared_input = self.prepare_input(image_text_sequence, images, texts)
                    prediction = self.vlm.generate(prepared_input)
                    results[base_index].append({
                        "index": index,
                        "prediction": prediction,
                        "gt": gt
                    })
                    result = {
                        "index": index,
                        "prediction": prediction,
                        "gt": gt
                    }
                    with open(self.output_path, 'a') as f:
                        f.write(json.dumps(result) + "\n")

        elif self.benchmark_name == "CRUX":
            samples = self.dataset.get_samples_by_split()

            # Load already processed results if resuming
            results = self.load_existing_results() if self.resume else []
            processed_ids = self.get_processed_ids()

            for split, data in samples.items():
                #if split == "scientific_paper":
                #   continue
                for item in tqdm(data, total=len(data), desc=f"{split}"):
                    # Skip if already processed
                    if item['id'] in processed_ids:
                        continue

                    image_text_sequence = item["image_text_sequence"]
                    images = item["images"]
                    texts = item["texts"]
                    gt = item["gt"]
                    question = item["question"]
                    image_to_find = item["image_to_find"]

                    prepared_input = self.prepare_input(image_text_sequence, images, texts)
                    prediction = self.vlm.generate(prepared_input)
                    if isinstance(prediction, dict) and 'thinking' in prediction and 'summary' in prediction:
                        final_answer = prediction['summary']
                        thinking = prediction['thinking']
                    else:
                        final_answer = prediction
                        thinking = ""
                    results.append({
                        "split": split,
                        "question": question,
                        "image_to_find": image_to_find,
                        "prediction": final_answer,
                        "gt": gt
                    })
                    result = {
                        "split": split,
                        "id": item['id'],
                        "question": question,
                        "image_to_find": image_to_find,
                        "original_prediction": prediction,
                        "thinking": thinking,
                        "parsed_prediction": prediction.split('Final Answer:')[-1].strip() if isinstance(prediction, str) else final_answer,
                        "gt": gt
                    }
                    with open(self.output_path, 'a') as f:
                        f.write(json.dumps(result) + "\n")
        elif self.benchmark_name == "VEGA":
            dataset_splits = self.dataset.get_samples_by_split()
            results = []
            for split, data in dataset_splits.items():
                print(f"Evaluating {split} split with {len(data)} samples for {self.benchmark_name}")
                for item in tqdm(data, total=len(data)):
                    image_text_sequence = item["image_text_sequence"]
                    images = item["images"]
                    texts = item["texts"]
                    gt = item["answer"]
                    id = item["id"]
                    truth_fig_idx = item["truth_fig_idx"]

                    prepared_input = self.prepare_input(image_text_sequence, images, texts)
                    prediction = self.vlm.generate(prepared_input)
                    results.append({
                        "split": split,
                        "id": id,
                        "truth_fig_idx": truth_fig_idx,
                        "prediction": prediction.strip(),
                        "gt": gt
                    })
                    result = {
                        "split": split,
                        "id": id,
                        "truth_fig_idx": truth_fig_idx,
                        "prediction": prediction.strip(),
                        "gt": gt
                    }
                    with open(self.output_path, 'a') as f:
                        f.write(json.dumps(result) + "\n")

        return results

    def calculate_score(self, results):
        """
        Compare predictions vs GT and compute evaluation score.
        """
        if self.benchmark_name == "FCMR":
            for split in ["easy", "medium", "hard"]:
                split_results = [r for r in results if r["split"] == split]

                correct = sum(1 for r in split_results if r["prediction"].split('The answer is:')[-1].strip().lower().replace(" ", "").replace(".", "") == r["gt"].strip().lower().replace(" ", ""))
                total = len(split_results)
                accuracy = correct / total if total > 0 else 0
                print(f"Accuracy on {split} split: {accuracy:.4f}")
            overall_correct = sum(1 for r in results if r["prediction"].split('The answer is:')[-1].strip().lower().replace(" ", "").replace(".", "") == r["gt"].strip().lower().replace(" ", ""))
            overall_total = len(results)
            overall_accuracy = overall_correct / overall_total if overall_total > 0 else 0
            return overall_accuracy

        elif self.benchmark_name == "MMCR":
            # Circular evaluation: if all predictions for the base index are correct, count as correct
            correct_base_indices = 0
            total_base_indices = len(results)
            for base_index, items in results.items():
                if all(item["prediction"][0].strip().lower().replace(" ", "").replace(".", "") == item["gt"].strip().lower().replace(" ", "") for item in items):
                    correct_base_indices += 1
            accuracy = correct_base_indices / total_base_indices if total_base_indices > 0 else 0
            print(f"Circular evaluation accuracy: {accuracy:.4f}")
            return accuracy
        elif self.benchmark_name == "CRUX":
            for split in ["natural_image", "video", "scientific_paper"]:
                split_results = [r for r in results if r["split"] == split]
                golds = [r["gt"] for r in split_results]
                predictions = [r["prediction"].split("Answer:")[-1].strip() for r in split_results]
                scores, _, _, _ = CQA_evaluate(golds, predictions)
                print(f"Scores on {split} split: {scores}")
                continue
                ref_accuracy = []
                if self.use_cot:
                    def has_label_number(text: str) -> bool:
                        """
                        Returns True if the text contains 'image N', 'figure N', or 'table N'
                        (where N is a number), otherwise False.
                        Case-insensitive.
                        """
                        pattern = r"\b(?:image|figure|table) \d+\b"
                        return bool(re.search(pattern, text, re.IGNORECASE))
                    for r in split_results:
                        if not has_label_number(r['question']):
                            ref_correct = 0
                            if 'image_to_find' in r and r['image_to_find']:
                                for img in r['image_to_find']:
                                    if img.lower() in r["prediction"].lower() or re.sub(r"([a-zA-Z])([0-9])", r"\1 \2", img.lower()) in r["prediction"].lower():
                                        ref_correct += 1
                                ref_accuracy.append(ref_correct / len(r['image_to_find']))
                    print(f"Reference accuracy on {split} split (only for questions without image/figure/table in question): {np.mean(ref_accuracy) if len(ref_accuracy) > 0 else 0:.4f}")
            golds = [r["gt"] for r in results]
            predictions = [r["prediction"].split("Answer:")[-1].strip() for r in results]
            scores, _, _, _ = CQA_evaluate(golds, predictions)
            print(f"Overall Scores: {scores}")
            return scores["F1"]

        elif self.benchmark_name == "VEGA":
            scores = {}
            for split in ["iitc_4k", "iitc_8k"]:
                split_results = [r for r in results if r["split"] == split]
                rl, bleu, pic_acc = show_score(split_results)
                scores[split] = {"ROUGE-L": rl, "BLEU": bleu, "Picture Acc": pic_acc}

            return scores



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Vision-Language Model Benchmark Evaluation")
    parser.add_argument("--model_name_of_path", type=str, required=True, help="Name/Path of the VLM model")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save the output files")
    parser.add_argument("--benchmark_name", type=str, required=True, help="Name of the benchmark")
    parser.add_argument("--language", type=str, choices=["en", "ko"], required=True, default="en", help="Language of the benchmark")
    parser.add_argument("--do_sample", action="store_true", help="Whether to use sampling in generation")
    parser.add_argument("--temperature", type=float, default=1.0, help="Temperature for sampling")
    parser.add_argument("--use_cache", action="store_true", help="Whether to use cache during generation")
    parser.add_argument("--use_train_set", action="store_true", help="Whether to use the training set for evaluation (if applicable, e.g. for CRUX)", default=False)
    parser.add_argument("--max_new_tokens", type=int, default=256, help="Maximum new tokens to generate")
    parser.add_argument("--use_vllm", action="store_true", help="Whether to use VLLM for generation")
    parser.add_argument("--use_cot", action="store_true", help="Whether to use Chain-of-Thought prompting if applicable")
    parser.add_argument("--use_crux_model", action="store_true", help="Whether to use CRUX-specific model if applicable")
    parser.add_argument("--tensor_parallel_size", type=int, default=1, help="Tensor parallel size for VLLM")
    parser.add_argument("--device", type=str, default="0", help="Comma-separated list of GPU device numbers to use")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint if available")
    args = parser.parse_args()
    print(f"Evaluating {args.model_name_of_path} on {args.benchmark_name} benchmark")
    # Initialize model
    generate_kwargs = {
        "do_sample": args.do_sample,
        "temperature": args.temperature,
        #"use_cache": args.use_cache,
        "max_new_tokens": args.max_new_tokens
    }
    if args.use_crux_model and 'crux' not in args.model_name_of_path.lower():
        raise ValueError("use_crux_model is set to True but the model_name_of_path does not indicate a CRUX-specific model.")
    if args.use_vllm:
        if args.tensor_parallel_size > 1:
            model = LLM(
                model=args.model_name_of_path,
                max_model_len=32768,
                # max_model_len=40960,  # Increase max model length to accommodate longer contexts
                limit_mm_per_prompt={"image": 24},
                tensor_parallel_size=args.tensor_parallel_size,
                trust_remote_code=True,
                max_num_seqs=1,  # Process one at a time due to long context
                enforce_eager=False,
                dtype=torch.bfloat16  # Use bf16 to reduce memory usage
                # gpu_memory_utilization=0.9,  # Reduced to accommodate longer sequences
            )
            sampling_params = SamplingParams(
                temperature=0.0,
                max_tokens=args.max_new_tokens,
            )  # Reasonable output length
        else:
            raise NotImplementedError("Single GPU mode with vLLM is not implemented. Use --tensor_parallel_size > 1 or run without --use_vllm")

        vlm = VLMInference(model=model, model_name_of_path=args.model_name_of_path, use_vllm=args.use_vllm, sampling_params=sampling_params, generate_kwargs=generate_kwargs)
    else:
        vlm = VLMInference(model=None, model_name_of_path=args.model_name_of_path, use_vllm=args.use_vllm, sampling_params=None, generate_kwargs=generate_kwargs)
    print(f"vlm model: {vlm}")
    # Initialize evaluator
    # Generate output path with timestamp
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    prompt_type = "cot" if args.use_cot else "direct"
    model_name = os.path.basename(args.model_name_of_path.rstrip('/'))

    # If resuming, look for existing output file
    if args.resume:
        output_dir = os.path.join(args.output_dir, model_name)
        if os.path.exists(output_dir):
            # Find the most recent output file with matching prompt type
            existing_files = [f for f in os.listdir(output_dir) if f.startswith(f"{prompt_type}_") and f.endswith(".jsonl")]
            if existing_files:
                # Use the most recent file
                existing_files.sort(reverse=True)
                output_path = os.path.join(output_dir, existing_files[0])
                print(f"📂 Resuming from existing output: {output_path}")
            else:
                output_path = os.path.join(output_dir, f"{prompt_type}_{timestamp}.jsonl")
        else:
            output_path = os.path.join(output_dir, f"{prompt_type}_{timestamp}.jsonl")
    else:
        output_path = os.path.join(args.output_dir, model_name, f"{prompt_type}_{timestamp}.jsonl")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    evaluator = BenchmarkEvaluator(
        benchmark_name=args.benchmark_name,
        language=args.language,
        # use_train_set=args.use_train_set,
        model_name_of_path=args.model_name_of_path,
        output_path=output_path,
        use_cot=args.use_cot,
        vlm=vlm,
        use_crux_model=args.use_crux_model,
        resume=args.resume
    )

    # Run evaluation
    results = evaluator.evaluate()
    score = evaluator.calculate_score(results)

    print(f"Final score on {args.benchmark_name}: {score}")
