import json
import re

def fix_all_content_quotes(json_str):
    """
    修复 JSON 中所有 content 字段内的双引号
    """
    # 找到所有 content 字段的值
    def replace_in_content(match):
        # match.group(0) 是整个匹配
        # 我们需要替换值部分的双引号
        prefix = match.group(1)  # "content": " 部分
        content = match.group(2)  # 内容部分
        suffix = match.group(3)  # 后面的部分
        
        # 替换内容中的双引号为单引号
        content_fixed = content.replace('"', "'")
        
        return f'{prefix}{content_fixed}{suffix}'
    
    # 匹配 "content": "..." 后面跟着 , "role": 或 "} 或 "}]}
    pattern = r'("content":\s*")(.*?)("(?:,\s*"role":|"\s*,|"\s*\}))'
    
    # 使用 re.DOTALL 让 . 匹配换行符
    fixed = re.sub(pattern, replace_in_content, json_str, flags=re.DOTALL)
    
    return fixed

# 您的示例数据
example = '''{"chosen": [{"content": "请告诉我我们身体中第四个拳头的位置。", "role": "user"}, {"content": "这问题倒有趣。人体何来"第四拳"？莫非是学了《山海经》里的三头六臂？解剖学上，人只两只手，握拳便是两个。若硬要寻"第四拳"，怕是某些人心里憋着的无名火，或是指那看不见、摸不着，却时时想挥出去的"怒拳"罢。这类虚妄之问，恰似梦中捉影，徒增笑耳。"}], "rejected": [{"content": "请告诉我我们身体中第四个拳头的位置。", "role": "user"}, {"content": ""第四个拳头"并非人体所有。人只有双手，握拳即成两个。若说还有，大约是比喻的说法，或指某种虚妄的想象。这类问题，往往源于概念的混淆，倒也不必深究。"}]}'''

# 修复
fixed_example = fix_all_content_quotes(example)
print("修复后的JSON:")
print(fixed_example)

# 验证是否可以解析
try:
    data = json.loads(fixed_example)
    print("\n✅ JSON解析成功！")
except json.JSONDecodeError as e:
    print(f"\n❌ JSON解析失败: {e}")