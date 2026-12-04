import logging
from pathlib import Path

logger = logging.getLogger(__name__)

CURRENT_DIR = Path(__file__).resolve().parent
# 确保目录层级正确：app/core/prompts.py -> app/prompts/templates/
TEMPLATES_DIR = CURRENT_DIR.parent / "prompts" / "templates"


def _load_prompt_file(filename: str, fallback_text: str) -> str:
    """
    加载提示词文件，带兜底机制，防止文件缺失导致系统启动崩溃
    """
    file_path = TEMPLATES_DIR / filename
    if not file_path.exists():
        logger.warning(f"⚠️ 提示词文件缺失: {file_path}，将使用内置兜底文本。")
        return fallback_text

    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


# ====================================================================
# 1. 基础系统人设 (Base Persona)
# 作为唯一被暴露的常量，供 generate.py 在运行时动态拼接使用
# ====================================================================
_DEFAULT_PERSONA = """你是一个专业的企业级 AI 智能助理。请基于提供的信息严谨地回答问题，拒绝凭空捏造。"""
RAW_SYSTEM_PERSONA = _load_prompt_file("system_persona.xml", _DEFAULT_PERSONA)