from path_tool import get_abs_path
import os
import yaml


def _load_yaml(path: str, encoding: str = "utf-8") -> dict:
    """通用 YAML 加载器，使用 SafeLoader 防止任意代码执行，并自带文件/编码错误处理。"""
    with open(path, "r", encoding=encoding) as f:
        data = yaml.safe_load(f.read())
    if not isinstance(data, dict):
        raise ValueError(f"配置文件 {path} 期望为字典类型，实际为 {type(data).__name__}")
    return data


def load_rag_config(config_path: str = get_abs_path("config/rag.yml"), encoding: str = "utf-8"):
    return _load_yaml(get_abs_path_if_relative(config_path), encoding)


def load_chroma_config(config_path: str = get_abs_path("config/chroma.yml"), encoding: str = "utf-8"):
    return _load_yaml(get_abs_path_if_relative(config_path), encoding)


def load_prompts_config(config_path: str = get_abs_path("config/prompts.yml"), encoding: str = "utf-8"):
    return _load_yaml(get_abs_path_if_relative(config_path), encoding)


def load_agent_config(config_path: str = get_abs_path("config/agent.yml"), encoding: str = "utf-8"):
    return _load_yaml(get_abs_path_if_relative(config_path), encoding)


def get_abs_path_if_relative(p: str) -> str:
    """如果传入的是相对路径则转为绝对路径；已经绝对路径的则原样返回。"""
    if not os.path.isabs(p):
        return get_abs_path(p)
    return p


rag_conf = load_rag_config()
chroma_conf = load_chroma_config()
prompts_conf = load_prompts_config()
agent_conf = load_agent_config()
