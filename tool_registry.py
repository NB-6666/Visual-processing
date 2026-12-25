"""发现工具、生成 DeepSeek 工具描述，并执行模型发来的调用。"""

import json
import sqlite3
from importlib import import_module
from inspect import getdoc
from pkgutil import iter_modules

from pydantic import ConfigDict, TypeAdapter, ValidationError, validate_call

import tools


def discover_tools():
    """导入 tools 下的公开模块，模块里的 @tool 会在导入时执行。"""
    for module in iter_modules(tools.__path__):
        if not module.ispkg and not module.name.startswith("_"):
            import_module(f"tools.{module.name}")
    return tools.AUTO_TOOLS


def build_registry(functions):
    """用同一组函数生成本地注册表和发给模型的工具描述。"""
    registry = {}
    schemas = []
    for func in functions:
        name = func.__name__
        if name in registry:
            raise ValueError(f"工具重复注册：{name}")

        # 同一份类型注解既生成参数描述，也在调用前检查参数。
        registry[name] = validate_call(func, config=ConfigDict(strict=True))
        schemas.append({
            "type": "function",
            "function": {
                "name": name,
                "description": getdoc(func) or name,
                "parameters": TypeAdapter(func).json_schema(),
            },
        })
    return registry, schemas


TOOL_REGISTRY, TOOL_SCHEMAS = build_registry(discover_tools())


def execute_tool(tool_call, registry=TOOL_REGISTRY):
    """把模型发来的 JSON 参数交给工具，并将结果转回文本。"""
    name = tool_call.function.name
    func = registry.get(name)
    if func is None:
        return "工具不存在，无法执行"

    try:
        arguments = json.loads(tool_call.function.arguments)
    except (json.JSONDecodeError, TypeError):
        return "工具参数不是有效的 JSON"
    if not isinstance(arguments, dict):
        return "工具参数必须是 JSON 对象"

    print("调用工具：", name)
    try:
        result = func(**arguments)
    except ValidationError as error:
        issue = error.errors(include_input=False)[0]
        param = ".".join(map(str, issue["loc"]))
        return f"工具参数 {param} 不符合要求，请检查参数名称、类型和取值范围。"
    except ValueError as error:
        return f"工具执行失败：{error}"
    except sqlite3.Error:
        return "数据库操作失败，请检查数据库。"
    except OSError:
        return "文件操作失败，请检查路径和访问权限。"
    except TypeError:
        return "工具调用失败，请检查参数。"

    if isinstance(result, str):
        return result
    try:
        return json.dumps(result, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError):
        return "工具结果无法转换为 JSON，请返回可序列化的数据。"
