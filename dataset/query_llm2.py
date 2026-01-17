import json
import argparse

def extract_chosen_to_conversation(input_file, output_file):
    """
    从源 JSONL 文件中读取每一行，提取 "chosen" 字段，
    然后以 {"conversation": chosen} 的格式写入新文件。
    """
    processed_count = 0
    skipped_count = 0
    
    with open(input_file, 'r', encoding='utf-8') as fin, \
         open(output_file, 'w', encoding='utf-8') as fout:
        
        for line_num, line in enumerate(fin, 1):
            line = line.strip()
            if not line:
                continue
                
            try:
                data = json.loads(line)
                chosen = data.get("chosen")
                
                if chosen is None or not isinstance(chosen, list):
                    print(f"第 {line_num} 行：未找到有效的 'chosen' 字段或格式不正确，跳过")
                    skipped_count += 1
                    continue
                
                # 直接构造新格式
                new_entry = {
                    "conversation": chosen
                }
                
                # 写入新 jsonl（保持原列表结构）
                fout.write(json.dumps(new_entry, ensure_ascii=False) + '\n')
                processed_count += 1
                
            except json.JSONDecodeError as e:
                print(f"第 {line_num} 行 JSON 解析失败: {e}")
                skipped_count += 1
                continue
            except Exception as e:
                print(f"第 {line_num} 行处理失败: {e}")
                skipped_count += 1
                continue
    
    print(f"\n处理完成！")
    print(f"源文件: {input_file}")
    print(f"输出文件: {output_file}")
    print(f"成功处理行数: {processed_count}")
    print(f"跳过/失败行数: {skipped_count}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="从 DPO JSONL 中提取 chosen 字段，转换为 conversation 格式")
    parser.add_argument("--input", required=True, help="输入的源 JSONL 文件路径")
    parser.add_argument("--output", required=True, help="输出的新 JSONL 文件路径")
    
    args = parser.parse_args()
    
    extract_chosen_to_conversation(args.input, args.output)