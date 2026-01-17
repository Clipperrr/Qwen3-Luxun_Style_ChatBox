import json
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
import torch
import os, re

os.environ["TOKENIZERS_PARALLELISM"] = "false"


class PretrainDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length=512):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = self.load_data(data_path)

    def load_data(self, path):
        samples = []
        with open(path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                data = json.loads(line.strip())
                samples.append(data)
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]

        # 构建输入文本
        encoding = self.tokenizer(
            str(sample['text']),
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        input_ids = encoding.input_ids.squeeze()
        loss_mask = (input_ids != self.tokenizer.pad_token_id)

        X = torch.tensor(input_ids[:-1], dtype=torch.long)
        Y = torch.tensor(input_ids[1:], dtype=torch.long)         
        loss_mask = torch.tensor(loss_mask[1:], dtype=torch.long)  #仅仅对非pad位置计算loss
        return X, Y, loss_mask
    
class CSVDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length=512):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length

        self.im_start = tokenizer.convert_tokens_to_ids("<|im_start|>")
        self.im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")

        self.samples = self.load_data(data_path)

    def load_data(self, data_path):
        import pandas as pd
        import re

        df = pd.read_csv(data_path)
        samples = []

        # 预留 <|im_start|> + <|im_end|>
        max_len = self.max_length - 2

        for _, row in df.iterrows():
            text = str(row["context"]).strip()
            if not text:
                continue

            # 按鲁迅友好的标点切句
            sentences = re.split(r'(?<=[。！？])', text)

            buf_ids = []

            for sent in sentences:
                sent = sent.strip()
                if not sent:
                    continue

                sent_ids = self.tokenizer.encode(
                    sent, add_special_tokens=False
                )

                if len(buf_ids) + len(sent_ids) <= max_len:
                    buf_ids.extend(sent_ids)
                else:
                    if buf_ids:
                        samples.append({
                            "input_ids": (
                                [self.im_start] +
                                buf_ids +
                                [self.im_end]
                            )
                        })
                    buf_ids = sent_ids

            # 收尾
            if buf_ids:
                samples.append({
                    "input_ids": (
                        [self.im_start] +
                        buf_ids +
                        [self.im_end]
                    )
                })

        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        ids = self.samples[index]["input_ids"]

        ids = ids[:self.max_length]
        pad_len = self.max_length - len(ids)
        if pad_len > 0:
            ids = ids + [self.tokenizer.pad_token_id] * pad_len

        input_ids = torch.tensor(ids[:-1], dtype=torch.long)
        labels = torch.tensor(ids[1:], dtype=torch.long)

        loss_mask = (labels != self.tokenizer.pad_token_id).long()
        lengths = loss_mask.sum() - 1
        loss_mask[lengths] = 5

        return input_ids, labels, loss_mask

class SFTDataset(Dataset):
    """
    Qwen-style SFT Dataset
    - 使用 apply_chat_template
    - loss 仅计算 assistant 回复
    - 不依赖 bos / eos token hack
    """

    def __init__(self, jsonl_path, tokenizer, max_length=512):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = self._load_data(jsonl_path)

        # 必须存在
        assert tokenizer.pad_token_id is not None, "tokenizer 必须有 pad_token_id"

    def __len__(self):
        return len(self.samples)

    def _load_data(self, path):
        samples = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                samples.append(json.loads(line))
        return samples

    def __getitem__(self, idx):
        sample = self.samples[idx]
        conversations = sample["conversations"]

        input_ids = []
        loss_mask = []

        # === 核心：逐条 message 构建 ===
        for msg in conversations:
            # 单条 message → chat template
            text = self.tokenizer.apply_chat_template(
                [msg],
                tokenize=False,
                add_generation_prompt=False
            )
            text = text.strip()
            ids = self.tokenizer(
                text,
                add_special_tokens=False
            ).input_ids
            input_ids.extend(ids)

            if msg["role"] == "assistant":
                # assistant：只监督回答 token（第一个 token 不算）
                loss_mask.extend([0] * 3 + [1] * (len(ids) - 3))
            else:
                # user / system：完全不算 loss
                loss_mask.extend([0] * len(ids))
        # === 截断 ===
        input_ids = input_ids[:self.max_length]
        loss_mask = loss_mask[:self.max_length]
        # for i, (tid, m) in enumerate(zip(input_ids, loss_mask)):
        #     print(i, self.tokenizer.decode([tid]), m)
        # === padding ===
        pad_len = self.max_length - len(input_ids)
        if pad_len > 0:
            input_ids += [self.tokenizer.pad_token_id] * pad_len
            loss_mask += [0] * pad_len
        # === 构造自回归训练数据 ===
        X = torch.tensor(input_ids[:-1], dtype=torch.long)
        Y = torch.tensor(input_ids[1:], dtype=torch.long)
        loss_mask = torch.tensor(loss_mask[1:], dtype=torch.long)

        return X, Y, loss_mask

class DPODataset(Dataset):
    def __init__(self, file_path, tokenizer, max_length=4096):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.pad_id = tokenizer.pad_token_id or 0

        with open(file_path, 'r', encoding='utf-8') as f:
            self.data = [json.loads(line) for line in f]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        item = self.data[index]

        chosen_ids, chosen_mask = self._build_one(item["chosen"])
        rejected_ids, rejected_mask = self._build_one(item["rejected"])

        return {
            "x_chosen": chosen_ids[:-1],
            "y_chosen": chosen_ids[1:],
            "mask_chosen": chosen_mask[1:],
            "x_rejected": rejected_ids[:-1],
            "y_rejected": rejected_ids[1:],
            "mask_rejected": rejected_mask[1:],
        }

    def _build_one(self, messages):
        # 完整对话
        full_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False
        ).strip()

        full_enc = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",       
            return_attention_mask=True
        )

        input_ids = full_enc["input_ids"]
        attn_mask = full_enc["attention_mask"]

        # 计算 assistant 起点
        assert messages[-1]["role"] == "assistant"

        prefix_text = self.tokenizer.apply_chat_template(
            messages[:-1],
            tokenize=False,
            add_generation_prompt=False
        ).strip()

        prefix_enc = self.tokenizer(
            prefix_text,
            truncation=True,
            max_length=self.max_length,
            padding=False                
        )

        assistant_start = len(prefix_enc["input_ids"])
        assistant_start = min(assistant_start, len(input_ids) - 1)

        # 3️⃣ 构造 loss mask
        loss_mask = [0] * len(input_ids)
        for i in range(assistant_start, len(input_ids)):
            if attn_mask[i] == 1:          # pad 永远不算
                loss_mask[i] = 1

        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(loss_mask, dtype=torch.long)
        )




class RLAIFDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_length=1024):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = self.load_data(jsonl_path)
        self.bos_id = tokenizer(f'{tokenizer.bos_token}assistant', add_special_tokens=False).input_ids
        self.eos_id = tokenizer(f'{tokenizer.eos_token}', add_special_tokens=False).input_ids

    def __len__(self):
        return len(self.samples)

    def load_data(self, path):
        samples = []
        with open(path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                data = json.loads(line.strip())
                samples.append(data)
        return samples

    def _create_chat_prompt(self, conversations):
        """构建符合ChatML格式的对话"""
        messages = []
        answer = ''
        for i, turn in enumerate(conversations):
            role = 'user' if i % 2 == 0 else 'assistant'
            messages.append({"role": role, "content": turn['content']})
            answer = turn['content']
        return self.tokenizer.apply_chat_template(
            messages[:-1],
            tokenize=False,
            add_generation_prompt=True  # 这里需要True
        ), answer

    def __getitem__(self, index):
        sample = self.samples[index]
        # 构建对话提示
        prompt, answer = self._create_chat_prompt(sample['conversations'])

        return {
            'prompt': prompt,
            'answer': answer
        }
class RewardDataset(Dataset):
    def __init__(self, jsonl_path, tokenizer, max_length=1024):
        super().__init__()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = self.load_data(jsonl_path)

    def __len__(self):
        return len(self.samples)

    def load_data(self, path):
        samples = []
        with open(path, 'r', encoding='utf-8') as f:
            for _, line in enumerate(f, 1):
                data = json.loads(line.strip())
                samples.append(data)
        return samples

    def __getitem__(self, index):
        sample = self.samples[index]
        conversation = sample['conversations']
        if isinstance(conversation, list):
            conversation = "\n".join([f"{msg['role']}: {msg['content']}" for msg in conversation])
        reward = float(sample['reward'])
        return {"conversation": conversation, "reward": reward}

if __name__ == "__main__":
    pass
