from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer
import torch
import random, numpy as np
import argparse
from model_lora import apply_lora, load_lora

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
    parser.add_argument('--max_new_tokens', default=600, type=int, help="最大生成长度（注意：并非模型实际长文本能力）")
    parser.add_argument('--temperature', default=0.85, type=float, help="生成温度，控制随机性（0-1，越大越随机）")
    parser.add_argument('--top_p', default=0.85, type=float, help="nucleus采样阈值（0-1）")
    parser.add_argument('--from_weight', default=None, type=str, help="load dict from which weight")
    parser.add_argument('--historys', default=0, type=int, help="携带历史对话轮数（需为偶数，0表示不携带历史）")
    parser.add_argument("--lora", default="None", type=str, help="是否加载lora")

    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained("../model", use_fast=False, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained("../model", device_map="auto", dtype=torch.bfloat16)

    if args.from_weight:
        ckp = f'../out/{args.from_weight}.pth'
        model.load_state_dict(torch.load(ckp, map_location=device), strict=True)

    if args.lora != "None":
        apply_lora(model, rank=32, alpha=64.0)
        load_lora(model, f'../out/{args.from_weight}-lora.pth')

    conversation = []
    input_mode = int(input('[0] 自动测试\n[1] 手动输入\n'))
    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    prompts = [
        '现代人动不动就说“我太难了”，你怎么看？',
        '有人说“躺平是当代青年的智慧”，你同意吗？',
        '假如你现在活在2025年，看到满屏的“内卷”“鸡娃”“凡尔赛”，第一反应是什么？',
        '教育界天天喊“素质教育”，结果孩子还是被卷成韭菜，你说这是为什么？',
        '朋友圈里人人都在晒幸福，你却觉得大家都像在演戏，你怎么想？',
        '有人说“成功学害人”，也有人说“没有成功学更害人”，你站哪边？',
        '现在年轻人动不动就emo、emo，你觉得这是病吗？还是另一种病？',
        '假如你今天要给当代中国人写一篇《纪念XX》式的文章，你会讽刺什么？'
    ]
    prompt_iter = prompts if input_mode == 0 else iter(lambda: input('👶: '), '')
    for prompt in prompt_iter:
        setup_seed(2026) # or setup_seed(random.randint(0, 2048))
        if input_mode == 0: print(f'👶: {prompt}')
        conversation = conversation[-args.historys:] if args.historys else []
        conversation.append({"role": "user", "content": prompt})
        templates = {"conversation": conversation, "tokenize": False, "add_generation_prompt": True}
        inputs = tokenizer.apply_chat_template(**templates)
        print(inputs)
        inputs = tokenizer(inputs, return_tensors="pt", truncation=True).to(device)
        print('🤖️: ', end='')
        generated_ids = model.generate(
            inputs=inputs["input_ids"], attention_mask=inputs["attention_mask"],
            max_new_tokens=args.max_new_tokens, do_sample=True, streamer=streamer,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.convert_tokens_to_ids("<|im_end|>"),
            top_p=args.top_p, temperature=args.temperature, repetition_penalty=1.1,
            no_repeat_ngram_size=3
        )
        response = tokenizer.decode(generated_ids[0][len(inputs["input_ids"][0]):], skip_special_tokens=True)
        conversation.append({"role": "assistant", "content": response})
        print('\n\n')


if __name__ == "__main__":
    main()