import json
import time
import requests

def validate_jsonl_line(line: str) -> bool:
    """验证一行是否为有效的JSON"""
    line = line.strip()
    if not line:
        return False
    try:
        data = json.loads(line)
        # 额外验证是否有基本的DPO结构
        if isinstance(data, dict):
            if "chosen" in data or "rejected" in data:
                return True
            # 如果没有这些字段，至少要是有效的JSON
            return True
        return True
    except json.JSONDecodeError:
        return False

def call_copilot_api(prompt: str):
    url = "https://api.modelarts-maas.com/v2/chat/completions"
    api_key = "Cpn1TYmORILMOkyRlnQdLyuhaFA_S9-musAHKX--dhw2W7PxU5j5QHhEllbW5L_VG4z5Im3sKcG4wrDezkMhTw"
    
    headers = {
        'Content-Type': 'application/json',
        'Authorization': f'Bearer {api_key}'
    }
    data = {
        "model": "deepseek-v3.2",
        "messages": [
            {"role": "system", "content": "只返回JSONL，不要其他内容"},
            {"role": "user", "content": prompt}
        ]
    }
    
    try:
        response = requests.post(url, headers=headers, json=data, verify=False, timeout=60)
        return response.json()
    except:
        return None

def process_batch(input_file, output_file):
    with open(input_file, 'r', encoding='utf-8') as f_in, \
         open(output_file, 'w', encoding='utf-8') as f_out:
        
        # 读取全部非空行，按批次处理（每次3行）
        lines = [ln for ln in (l for l in f_in) if ln.strip()]
        total = len(lines)
        batch_size = 5
        for batch_start in range(0, total, batch_size):
            batch_lines = lines[batch_start:batch_start+batch_size]
            items = []
            original_line_nums = []
            for offset, line in enumerate(batch_lines):
                if not line.strip():
                    continue
                try:
                    data = json.loads(line.strip())
                    items.append(data)
                    original_line_nums.append(batch_start + offset + 1)
                except Exception as e:
                    print(f"✗ 行{batch_start+offset+1}: JSON解析失败，跳过 ({e})")
            if not items:
                continue

            # 2. 构建批量prompt（一次输入多条）
            prompt = f"""基于以下对话生成鲁迅风格的DPO数据: {items}\n要求：\n- 保持用户问题且输出格式为{{"chosen": [{{"role": "user", "content": "问题"}}, {{"role": "assistant", "content": "鲁迅风格回答"}}], "rejected": [{{"role": "user", "content": "问题"}}, {{"role": "assistant", "content": "略逊风格回答"}}]}}\n- chosen: 要更偏向鲁迅风格（犀利、深刻)，reject要逊于chosen的不完美鲁迅风格回答\n- 一次输入包括{batch_size}行数据，每行输入返回对应一行JSONL，且只返回JSONL，不要其他内容\n- 关注是否有反讽?有批判性?是否自然?保证客观事实正确！"""
            # 3. 调用API（一次请求处理多条）
            try:
                response = call_copilot_api(prompt)
            except Exception as e:
                print(f"✗ 批次{batch_start+1}-{batch_start+len(batch_lines)} 调用API失败: {e}")
                time.sleep(1)
                continue

            if response and "choices" in response:
                reply = response["choices"][0]["message"]["content"]
                print(f"API回复(批次{batch_start+1}-{batch_start+len(batch_lines)}): {reply}")
                # 4. 尝试按行解析JSONL并写入 - 添加验证
                for idx, line in enumerate(reply.splitlines()):
                    line = line.strip()
                    if not line:
                        continue
                    
                    # 验证JSONL行格式
                    if not validate_jsonl_line(line):
                        print(f"✗ 第{batch_start+idx+1}行：不是有效的JSONL格式，跳过")
                        continue
                    
                    try:
                        dpo_data = json.loads(line)
                        f_out.write(json.dumps(dpo_data, ensure_ascii=False) + '\n')
                        # Map back to original input line number when可能
                        out_line_num = original_line_nums[idx] if idx < len(original_line_nums) else batch_start + idx + 1
                        print(f"✓ 第{out_line_num}行完成")
                    except Exception as e:
                        print(f"✗ 第{batch_start+idx+1}行：JSON解析失败: {e}")
            else:
                print(f"✗ 批次{batch_start+1}-{batch_start+len(batch_lines)}：API无效响应")
            time.sleep(1)

# 使用
if __name__ == "__main__":
    process_batch("./dpo.jsonl", "./luxun_dpo.jsonl")