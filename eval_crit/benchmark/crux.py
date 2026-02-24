import os
import pandas as pd
import json

class CRUX():
    def __init__(self, use_cot=True, use_train_set=False, language="en", mode="both") -> None:
        if use_cot:
            self.task_prompt = "Based on the provided images and text context, answer the question step by step. After explaining your reasoning, output the final answer in the format 'Final Answer: <your answer>' where <your answer> is a single word or phrase."
            '''
                self.task_prompt = """
                Based on the provided images and text context, answer the question step by step.
                Identify which image(s), figure(s), or table(s) contain the information needed to answer the question. Use the format 'image N', 'figure N', or 'table N' to refer to them.
                If multiple images/figures/tables are needed, list them all separated by commas.
                (for example: Reference Image: image 2 or Reference Image: figure 1, table 3).
                After explaining your reasoning, output the final results in the following format:
                Reference Image: <image/figure/table N, ...>
                Final Answer: <your answer>
                """
            '''

                #self.task_prompt = "Based on the provided images and text context, answer the question step by step. Indicate which image/figure/table you are referring to by 'image N', 'figure N', or 'table N' (where N is the number). After explaining your reasoning, output the final answer in the format 'Final Answer: <your answer>' where <your answer> is a single word or phrase."
        else:
            self.task_prompt = "Based on the provided images and text context, answer the question using a single word or phrase."

        self.dataset_split = {
            "natural_image": [],
            "video": [],
            "scientific_paper": []
        }

        self.root_dir = os.getenv("CRUX_DATA_DIR", "/workspace/data/CRIT")
        if language == "ko":
            eval_json_dir = os.path.join(self.root_dir, "eval_ko")
            self.natural_image_path = os.path.join(eval_json_dir, "scientific_paper_benchmark_final.json")
            self.video_path = os.path.join(eval_json_dir, "scientific_paper_benchmark_final.json")
            self.scientific_paper_path = os.path.join(eval_json_dir, "video_benchmark_final.json")
            with open(self.natural_image_path, 'r') as f:
                self.dataset_split["natural_image"] = json.load(f)
                for item in self.dataset_split["natural_image"]:
                    item["answer"] = item.pop("translated_answer")
                    item["question"] = item.pop("translated_question")
                    item["context"] = item.pop("translated_context")
        elif language == "en" and not use_train_set:
            eval_json_dir = os.path.join(self.root_dir, "eval")
            self.natural_image_path = os.path.join(eval_json_dir, "natural_image_benchmark_total_for_eval_refined.json")
            # self.video_path = os.path.join(eval_json_dir, "video_benchmark_total_for_eval_refined.json")
            # self.scientific_paper_path = os.path.join(eval_json_dir, "scientific_paper_benchmark_total_for_eval_refined.json")
            with open(self.natural_image_path, 'r') as f:
                self.dataset_split["natural_image"] = json.load(f)
            # with open(self.video_path, 'r') as f:
            #     self.dataset_split["video"] = json.load(f)
            # with open(self.scientific_paper_path, 'r') as f:
            #     self.dataset_split["scientific_paper"] = json.load(f)
        elif language == "en" and use_train_set:
            eval_json_dir = os.path.join(self.root_dir, "train")
            self.natural_image_path = os.path.join(eval_json_dir, "gqa_train_final_data_cot.jsonl")
            
            with open(self.natural_image_path, 'r') as f:
                self.dataset_split["natural_image"] = json.load(f)
        else:
            raise ValueError(f"Unsupported language: {language}")

        self.mode = mode

        self.image_dir = {
            "natural_image": self.root_dir,
            "video": self.root_dir,
            "scientific_paper": self.root_dir
        }

    def get_samples_by_split(self):
        converted_samples = {
            "natural_image": [],
            "video": [],
            "scientific_paper": []
        }
        print(f"Mode: {self.mode}")
        for split, data in self.dataset_split.items():
            for item in data:
                context = item["context"]
                images = item["images"]
                image_labels = item["image_labels"]
                question = item["question"]
                answer = item['answer'].strip()
                if '(' in answer and ')' in answer:
                    gt = answer.split('(')[0].strip()
                else:
                    gt = answer
                image_num_per_bin = item["image_num_per_bin"]
                image_to_find = item["image_to_find"]

                image_text_sequence = []
                image_counter = 0
                texts = []
                for i, image_num in enumerate(image_num_per_bin):
                    if image_num > 0:
                        for _ in range(image_num):
                            if split == "scientific_paper":
                                image_text_sequence.append('text')
                                texts.append(image_labels[image_counter])
                            image_text_sequence.append('image')
                            if self.image_dir[split] is not None:
                                image_path = os.path.join(self.image_dir[split], images[image_counter])
                                assert os.path.exists(image_path), f"Image path does not exist: {image_path}"
                                images[image_counter] = image_path
                            image_counter += 1
                    if i < len(context):
                        image_text_sequence.append('text')
                        texts.append(context[i])
                image_text_sequence.append('text')
                texts.append(f"\n\n{self.task_prompt}\nQuestion: {question}")


                # ------------------------------------------------------
                # MODE = IMAGE ONLY
                # Keep image list, remove text
                # ------------------------------------------------------
                if self.mode == "image_only":
                    image_text_sequence = ["image"] * len(images)
                    image_text_sequence.append("text")
                    texts = [f"\n\n{self.task_prompt}\nQuestion: {question}"]

                # ------------------------------------------------------
                # MODE = TEXT ONLY
                # Keep text, remove images
                # ------------------------------------------------------
                elif self.mode == "text_only":
                    full_text = "".join(texts) + f"\n\n{self.task_prompt}\nQuestion: {question}"
                    texts = [full_text]
                    image_text_sequence = ["text"]
                    images = []  # no images at all


                converted_samples[split].append({
                    "image_text_sequence": image_text_sequence,
                    "images": images,
                    "texts": texts,
                    "question": question,
                    "gt": gt,
                    "id": item["id"],
                    "image_to_find": image_to_find
                })

        return converted_samples