from ask_basic import basic_answer
from ask_enhanced import enhanced_answer

test_question = [
    "自攻螺丝锁滑牙的核心原因有哪些？",
    "PP材料为什么比ABS更容易出现滑牙问题？",
    "自攻螺丝预孔过小会导致什么问题？",
    "锁紧扭矩超标对塑胶螺纹有什么影响？",
    "如何通过螺丝设计来减少滑牙？",
    "塑胶件壁厚不均匀会导致哪些缺陷？",
    "ABS、PP、PC三种材料的最小拔模角度分别是多少？",
    "加强筋设计有哪些关键尺寸要求？",
    "注塑成型中熔接线是如何产生的？如何规避？",
    "玻纤增强型PA材料在设计时需要注意什么？"
]

results_basic = []
results_enhanced = []

for q in test_question:
    ans_basic = basic_answer(q)
    ans_enhanced = enhanced_answer(q)
    results_basic.append(ans_basic)
    results_enhanced.append(ans_enhanced)

# 保存结果到文本文件
with open("eval_results.txt", "w") as f:
    for i, q in enumerate(test_question):
        f.write(f"问题{i+1}: {q}\n")
        f.write(f"基础版: {results_basic[i]}\n")
        f.write(f"增强版: {results_enhanced[i]}\n")
        f.write("\n---\n")

