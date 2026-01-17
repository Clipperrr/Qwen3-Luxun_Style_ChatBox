from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer
import torch
import random, numpy as np
import argparse

def setup_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main():
    parser = argparse.ArgumentParser(description="MiniMind模型推理与对话")
    parser.add_argument('--max_new_tokens', default=800, type=int, help="最大生成长度（注意：并非模型实际长文本能力）")
    parser.add_argument('--temperature', default=0.85, type=float, help="生成温度，控制随机性（0-1，越大越随机）")
    parser.add_argument('--top_p', default=0.85, type=float, help="nucleus采样阈值（0-1）")
    parser.add_argument('--from_weight', default=None, type=str, help="load dict from which weight")

    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained("../model", use_fast=False, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained("../model", device_map="auto", dtype=torch.bfloat16)

    if args.from_weight:
        ckp = f'../out/{args.from_weight}.pth'
        model.load_state_dict(torch.load(ckp, map_location=device), strict=True)

    conversation = []
    input_mode = int(input('[0] 自动测试\n[1] 手动输入\n'))
    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    
    prompt_iter = iter(lambda: input('👶: '), '')
    for prompt in prompt_iter:
        setup_seed(2026) # or setup_seed(random.randint(0, 2048))
        if input_mode == 0: print(f'👶: {prompt}')
        #inputs = tokenizer.bos_token + prompt
        inputs = tokenizer("<|im_start|>"+prompt, return_tensors="pt", truncation=True).to(device)
        print('🤖️: ', end='')
        generated_ids = model.generate(
            inputs=inputs["input_ids"], attention_mask=inputs["attention_mask"],
            max_new_tokens=args.max_new_tokens, do_sample=True, streamer=streamer,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.convert_tokens_to_ids("<|im_end|>"),
            top_p=args.top_p, temperature=args.temperature, repetition_penalty=1.1,
            no_repeat_ngram_size=3
        )
        response = tokenizer.decode(generated_ids[0][len(inputs["input_ids"][0]):], skip_special_tokens=True)
        print('\n\n')


if __name__ == "__main__":
    main()