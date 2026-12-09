"""处方映射：把"诊断结果"变成"今天该做什么"。

背景：模型能算出"哪类错误复发风险高"，但只给概率数字对学习者没有用——
学习者看完报告仍然不知道该做什么。这一层补上那个缺口。

设计原则（三条）：
1. **每类错误对应一种最小可行动作**，不是泛泛的"多复习"。动作必须能当场执行。
2. **按认知性质分组**，不按错误条数分组。规则型错误（冠词/语法）练几轮就能自动化，
   记忆型错误（搭配）必须靠高频重现。这是异质性分析的直接推论：
   难度 ≠ 遗忘速度，所以间隔要按"错误性质"给，而不是按"错得多"给。
3. **间隔建议标注为启发式**。我们没有 11 类错误各自的实测遗忘曲线
   （语料无时序），所以 interval 是基于认知性质推断的先验，不是观测值。
   这一点必须在输出里显式声明，不能伪装成数据结论。
"""

from __future__ import annotations

from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class Prescription:
    tag: str
    nature: str            # 认知性质
    interval_days: int     # 建议复习间隔（启发式先验，非实测）
    action: str            # 一句话动作
    drill: str             # 练习形式
    success: str           # 判定标准
    rationale: str         # 为什么这样练

    def to_dict(self) -> dict:
        return asdict(self)


# 11 类中式错误 → 处方
# interval_days 依据认知性质分四档：
#   记忆型 3-7 天 / 规则型 14-30 天 / 文体型 7-14 天 / 重构型 7-14 天
PRESCRIPTIONS: dict[str, Prescription] = {
    "搭配错误": Prescription(
        tag="搭配错误", nature="记忆型（高频、靠重现）", interval_days=3,
        action="主动回忆搭配，不许看答案先想 3 秒",
        drill="给中文或错误句，先默写地道搭配，再对照 good 句。错一次就当场跟读一遍正确形式",
        success="连续两轮不看答案写对",
        rationale="搭配是任意约定，没有规律可推，只能靠多次成功提取来固化。"
                  "这类错误忘得最快，所以间隔最短、频次最高。",
    ),
    "固定句式": Prescription(
        tag="固定句式", nature="记忆型（模板识别）", interval_days=5,
        action="看到模板开头就改写成自然句式",
        drill="给 5 个 With the development of / With the advent of 开头的句子，全部改写",
        success="5 句里至少 4 句改对且不改变原意",
        rationale="模板的问题不是语法错，而是被考官识别为背诵。要靠反复改写建立"
                  "「条件反射式的替换」，考场上才来得及换。",
    ),
    "学术语域": Prescription(
        tag="学术语域", nature="文体型（需要主动产出）", interval_days=10,
        action="把口语化表达改写成学术句",
        drill="给口语句（I think / very happy / a lot of），逐句改成书面表达，再自评是否丢了信息",
        success="改写后信息量不减少、且不出现第一人称情绪词",
        rationale="语域错误在 TR/ LR 两项都扣分，但它不是知识点而是习惯。"
                  "只能通过反复改写建立新的默认写法。",
    ),
    "数量表达": Prescription(
        tag="数量表达", nature="规则+记忆混合", interval_days=7,
        action="可数与不可数、倍数表达二选一辨析",
        drill="10 组二选一：number of / amount of、three times as high as / three times more than",
        success="10 组全对，且能说出为什么",
        rationale="这类错误一半靠规则（不可数名词），一半靠记忆（倍数表达歧义）。"
                  "混合性质决定它需要中等间隔加规则复盘。",
    ),
    "连接词": Prescription(
        tag="连接词", nature="规则型（逻辑关系）", interval_days=14,
        action="判断两句之间的逻辑关系，再选连接词",
        drill="给 8 组句子对（因果/转折/递进/让步），只填连接词，不写整句",
        success="8 组全对，且不出现 Although…but、Because…so 双连接",
        rationale="规则型错误一旦理解就能自动化，练太多是浪费。"
                  "重点是识别「中文成对连接词」这个陷阱。",
    ),
    "语法错误": Prescription(
        tag="语法错误", nature="规则型（最易自动化）", interval_days=21,
        action="找出句中的语法错并改正",
        drill="给 10 个句子（时态/情态/非谓语），标出错处并改正，只需改一处",
        success="10 题至少 9 题定位准确",
        rationale="时态、情态动词、非谓语属于硬规则，短期集中练就能固化。"
                  "间隔给长，避免把时间浪费在已经掌握的内容上。",
    ),
    "冠词": Prescription(
        tag="冠词", nature="规则型（高频、单点易错）", interval_days=21,
        action="a / an / the / 零冠词 四选一",
        drill="15 个填空（含 by bike、at school、the 1990s 这类固定用法）",
        success="15 题至少 14 题正确",
        rationale="冠词规则少但触发频率极高，性价比最高的一类。"
                  "规则型 → 长间隔，一次练透即可。",
    ),
    "句子直译": Prescription(
        tag="句子直译", nature="重构型（英语思维）", interval_days=10,
        action="把中文直译句重写成英语思维句",
        drill="给 6 个直译句（主语长串、It is good for us to…），先标出「哪里像中文」，再重写",
        success="重写后主语不再是长串名词短语",
        rationale="直译错误的根源是「先想中文再翻译」。要练的是换主语、换语序的动作，"
                  "不是背句子。",
    ),
    "观点表达": Prescription(
        tag="观点表达", nature="重构型（搭配+立场）", interval_days=10,
        action="把非标准观点引导语替换成标准表达",
        drill="8 个开头（According to my opinion / In my point of view）逐一替换为 In my view / I would argue that",
        success="8 个全换对，且同段不重复同一引导语",
        rationale="这类错误高度模式化，替换清单很短。练到能条件反射即可。",
    ),
    "名词化": Prescription(
        tag="名词化", nature="文体型（动词化改写）", interval_days=14,
        action="把 -tion 名词结构改写回动词",
        drill="6 个句子（The implementation of X requires…）改写成 Implementing X requires…",
        success="改写后句子更短且意思不变",
        rationale="名词化不是错，是臃肿。要靠「能不能改成动词」这一判断反复练。",
    ),
    "程度表达": Prescription(
        tag="程度表达", nature="文体型（词汇升级）", interval_days=14,
        action="把 very + 形容词升级为精确词",
        drill="10 个 very + adj，替换成 crucial / essential / significant / considerable，并说明差别",
        success="10 个替换后语义不夸大也不减弱",
        rationale="very 是口语标记。升级词汇的同时要理解强度差异，否则会过度夸张。",
    ),
}


# 认知性质 → 默认间隔（当出现未登记的新标签时兜底）
DEFAULT_BY_NATURE = {"记忆型": 5, "规则型": 21, "文体型": 12, "重构型": 10}


def prescribe(tag: str, risk: float | None = None) -> dict:
    """单类处方。risk 只影响优先级，不改变动作与间隔。"""
    p = PRESCRIPTIONS.get(tag)
    if p is None:
        return {"tag": tag, "error": "未登记的标签，请先补充 PRESCRIPTIONS"}
    out = p.to_dict()
    out["risk"] = risk
    return out


def daily_plan(risks: dict[str, float], top_k: int = 3, min_risk: float = 0.15) -> list[dict]:
    """今日处方：按复发风险排序，取前 K 个超过阈值的类别。

    这是模型输出 → 学习动作的接口。输入形如 {"冠词": 0.42, "搭配错误": 0.31, ...}，
    输出可直接展示给学习者的行动清单。
    """
    ranked = sorted(
        ((t, r) for t, r in risks.items() if r >= min_risk and t in PRESCRIPTIONS),
        key=lambda x: -x[1],
    )[:top_k]
    plan = []
    for i, (tag, risk) in enumerate(ranked, 1):
        item = prescribe(tag, risk)
        item["rank"] = i
        item["priority"] = "高" if risk >= 0.35 else ("中" if risk >= 0.22 else "低")
        plan.append(item)
    return plan


def all_prescriptions() -> list[dict]:
    return [PRESCRIPTIONS[k].to_dict() for k in PRESCRIPTIONS]
