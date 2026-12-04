import logging
from functools import lru_cache
from langchain_core.prompts import PromptTemplate
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

# 【关键契约引入】使用 Flash 模型执行评估，将 Self-RAG 的纠错延迟降至最低
from app.services.llm import get_flash_llm,get_lite_llm

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_retrieval_grader():
    """
    文档相关性打分器 (Flash 极速版)
    利用系统指令隔离 (System Message) 提升指令服从度。
    """
    logger.info("Initializing Retrieval Grader (Flash)...")

    # 优化 1: 改用 ChatPromptTemplate 区分 System 和 Human 角色
    prompt = ChatPromptTemplate.from_messages([
        ("system", """你是一个无情的文档相关性过滤引擎。
        任务：评估提供的[文档内容]是否对解答[提问]具有直接或间接的参考价值。
        
        【严苛判定标准】
        - 🟢 相关 (输出 'yes')：文档中包含能够直接回答问题的信息，或包含解答该问题必不可少的前置原理/上下文。
        - 🔴 无关 (输出 'no')：文档仅包含与问题字面相同的实体（如相同的工具名），但在语义层面无法解答用户的实际疑问；或完全是不相干的废话。
        
        【格式强制约束】
        绝对禁止任何寒暄、解释、标点符号或 Markdown 语法。
        你的输出只能且必须是小写字母构成的单词：yes 或 no。"""),
        ("human", "提问: {question}\n\n文档内容: {document}")
    ])

    # 优化 2: 确保你的 get_lite_llm() 内部配置了 temperature=0.0 以消除随机性
    return prompt | get_lite_llm() | StrOutputParser()


def _clean_boolean_output(text: str) -> str:
    text = text.lower().strip()
    if "yes" in text:
        return "yes"
    elif "no" in text:
        return "no"
    return "no" # 默认保守判定（或者交由外部重试）

@lru_cache(maxsize=1)
def get_hallucination_grader():
    logger.info("Initializing Hallucination Grader (FAST_MODEL)...")
    prompt = PromptTemplate(
        template="""你是一个严格的评分员，负责评估 LLM 的回答是否由提供的上下文支撑。

        事实文档/原始提问: \n {documents} \n {question} \n
        系统指令 (System Prompt): \n {system_prompt} \n
        LLM 回答: {generation}

        评分规则：
        1. 事实验证：如果回答中的客观事实（如实体、核心数据）能在原文中找到，输出 'yes'。
        2. ⚠️ 格式豁免：执行系统指令生成的特定结构（如：风险提示、拒绝投递、匹配度打分）是合规的，绝不可判定为幻觉。
        3. 🌟 逻辑推演豁免 (核心)：当回答处于“JD审计/简历评估/代码审查”模式时，基于文本进行的合理推测（如：推测加班风险、内耗风险、技术降维打击）属于高级逻辑推演！只要没有凭空捏造原始数据（如修改薪资数额），必须绝对输出 'yes'！
        4. 只有当回答毫无根据地捏造了输入中完全不存在的客观实体或硬指标时，才输出 'no'。

        只输出 'yes' 或 'no'，严禁任何其他字符。""",
        input_variables=["documents", "question", "system_prompt", "generation"],
    )
    return prompt | get_flash_llm() | StrOutputParser() | RunnableLambda(_clean_boolean_output)


@lru_cache(maxsize=1)
def get_answer_grader():
    logger.info("Initializing Answer Grader (FAST_MODEL)...")
    prompt = PromptTemplate(
        template="""你是一个严格的评分员，评估回答是否对原始问题做出了有效的回应。
        问题: {question}
        回答: {generation}

        评分规则：
        1. 回答直接解答了原始问题，输出 'yes'。
        2. ⚠️核心豁免规则：如果回答明确告知“无法找到具体答案/未提及”，这是负责任的防误导回答，务必输出 'yes'。
        3. 只有当回答胡言乱语、刻意回避且不说明原因、答非所问时，才输出 'no'。

        只输出 'yes' 或 'no'。""",
        input_variables=["question", "generation"],
    )
    return prompt | get_flash_llm() | StrOutputParser() | RunnableLambda(_clean_boolean_output)


@lru_cache(maxsize=1)
def get_question_rewriter():
    logger.info("Initializing Question Rewriter (FAST_MODEL)...")
    prompt = PromptTemplate(
        template="""你是一个提问优化专家。分析原始问题，并结合其潜在意图，重写出一个更有利于在向量库和搜索引擎(Google/Tavily)中检索的提问。
        原始问题: {question}

        要求：
        1. 提取最核心的关键词和实体。
        2. 补全可能缺失的上下文。
        3. ⚠️绝对不能改变原始意图，保留原问题中的时间、地点、特定语言等限制条件。
        4. 请直接输出优化后的单一文本提问，绝对不要输出解释、问候语或 "优化后的提问是：" 等前缀。""",
        input_variables=["question"],
    )
    # 此处不需要 boolean 清洗，直接输出文本即可
    # 建议加上 .strip() 去除可能产生的换行
    return prompt | get_flash_llm() | StrOutputParser() | RunnableLambda(lambda x: x.strip())