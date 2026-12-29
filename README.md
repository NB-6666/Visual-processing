# Vision Agent

一个用 Python 编写的命令行助手。你可以直接调用 OpenCV 工具处理本地图片，也可以用中文描述任务，让 DeepSeek 选择工具并根据上一步的结果继续处理。SQLite 保存对话，Pydantic 根据函数签名生成工具说明并校验参数。

例如，给定一张彩色图片，依次生成灰度图、按阈值 150 生成黑白图，再读取黑白图的尺寸和通道数。每一步都能单独运行，也能通过返回的 `output_path` 串起来。

| 我想做什么 | 从哪里开始 |
| --- | --- |
| 离线演示垫片计数和分割评估 | `python examples/parts_demo.py`，自动生成样图和真实标注 |
| 离线扫描单页文档 | 把照片放在 `images/document.jpg`，运行 `python examples/document_demo.py` |
| 离线查看图片信息 | `python agent.py ".\sample.jpg"` |
| 离线生成灰度图 | `python -m tools.gray_image ".\sample.jpg"` |
| 让 DeepSeek 选择工具 | 配置环境变量后运行 `python main.py` |
| 开发新工具 | 参考 [灰度化工具](tools/gray_image.py)，在 `tools/` 下新建模块 |
| 运行自动化测试 | `python -m unittest discover -s tests -v` |

## 快速开始

以下命令在项目根目录的 PowerShell 中运行。项目已在 Windows、Python 3.12 和 Conda 环境 `vision_agent` 下验证。

### 1. 准备 Python 环境

已有 `vision_agent` 环境时跳过第一行。终端已经显示 `(vision_agent)` 时也可以跳过第二行。

```powershell
conda create -n vision_agent python=3.12 -y
conda activate vision_agent
python -m pip install -r requirements.txt
```

用 `python -c "import sys; print(sys.executable)"` 查看正在使用的解释器。[VS Code 工作区设置](.vscode/settings.json) 包含本机 Anaconda 和 PowerShell 路径，换电脑后请按实际安装位置调整。

### 2. 先在本地验证

无需 API 密钥。直接运行第一行会初始化 SQLite，并打印已保存的消息数。后两行需要一张图片，请把 `.\sample.jpg` 换成实际路径，路径含空格时保留引号。

```powershell
python agent.py
python agent.py ".\sample.jpg"
python -m tools.gray_image ".\sample.jpg"
```

灰度化成功后，终端会打印 `output_path`。生成的 PNG 保存在项目的 `outputs/` 下，文件名带操作名和随机后缀。程序会自动创建目录并保留原图。

### 3. 启用 DeepSeek 对话

在项目根目录创建 `.env`，或在当前环境设置同名变量。将第一行的值替换为自己的密钥。如果系统环境变量中已有密钥，可省略这一行。

```dotenv
DEEPSEEK_API_KEY=填写自己的密钥
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-flash
```

```powershell
python main.py
```

启动后会列出可用工具。可以在 `你：` 提示符后试试下面的任务。

> 将 D:\images\sample.jpg 转成灰度图，再用阈值 150 对灰度图做二值化。读取最后生成的图片，告诉我宽度、高度、通道数和两个输出路径。

也可以选一张允许上传的图片，试试同时检测和描述。

> D:\images\sample.jpg 里有几个人？他们在做什么？不用保存标注图。

把示例路径换成你的图片路径。输入 `exit` 退出。终端显示决策轮次、调用的工具及本轮 Token 用量，合计包括对话请求和图片理解工具成功返回的用量。

**数据范围**　对话模式会把问题、最近的对话、工具描述和工具返回值发送给模型，其中可能包含本地路径和历史查询结果。`describe_image` 还会将图片编码为 PNG，连同问题发给配置的云端模型，可能产生费用。直接用 `run_tool()` 调用它也会联网。如需完全离线处理，请直接调用下方示例中的本地工具。

## 运行学习示例

四个演示脚本都放在 [examples/](examples/)。以下命令从项目根目录运行。如果已经进入 `examples/`，去掉命令中的 `examples/` 前缀即可。脚本自动定位项目根目录，生成的图片仍保存在根目录的 `outputs/` 中。手动传入的相对图片路径以当前终端目录为准。

| 示例 | 运行命令 | 准备工作 |
| --- | --- | --- |
| [文档扫描](examples/document_demo.py) | `python examples/document_demo.py` | 准备 `images/document.jpg`，全程离线 |
| [垫片计数](examples/parts_demo.py) | `python examples/parts_demo.py` | 运行时生成样图，全程离线 |
| [YOLO 目标检测](examples/yolo_demo.py) | `python examples/yolo_demo.py "D:\images\sample.jpg"` | 安装 Ultralytics，根目录放置 `yolo11n.pt`。省略路径会尝试原来的本机 WIDER 样图 |
| [云端图片理解](examples/vision_demo.py) | `python examples/vision_demo.py "D:\images\sample.png"` | 配置上文的环境变量。仅传入允许上传的图片，云端调用可能产生费用 |

将示例中的 `D:\images\sample.jpg`、`D:\images\sample.png` 替换为实际路径。云端图片理解支持 PNG、JPEG 和 WebP。也可以在项目根目录以模块方式运行，例如 `python -m examples.parts_demo --touching`。

## 工业视觉练习：为什么 6 个垫片只数到了 5 个？

在项目根目录运行 [parts_demo.py](examples/parts_demo.py)。它生成 6 个垫片、3 粒亮噪点和一张由已知几何位置生成的真实标注图。右下角的垫片亮度为 145，其他垫片为 215。脚本直接使用 Agent 的工具注册表，无需联网、模型权重或额外数据。

```powershell
python examples/parts_demo.py
python examples/parts_demo.py --min-area 1
python examples/parts_demo.py --threshold 150
python examples/parts_demo.py --touching
```

先打开终端给出的“对照图”。左侧是原图，中间是二值图，右侧的绿框标出保留区域，橙色十字标出质心。每次只改一个条件。

| 改动 | 原始区域数 | 保留区域数 | 二值图 IoU | 怎样解释结果 |
| --- | ---: | ---: | ---: | --- |
| 默认阈值 127，最小面积 100 | 9 | 6 | 99.78% | 每粒噪点只有 29 个像素，被面积条件排除 |
| 最小面积降为 1 | 9 | 9 | 99.78% | 3 粒噪点也被计数，二值图本身没有改变 |
| 亮度阈值提高到 150 | 8 | 5 | 83.15% | 较暗的垫片消失，漏掉 6472 个前景像素 |
| 左上两片相接 | 8 | 5 | 99.78% | 两片合成一个连通域，最大外接框宽度从 101 增至 201 像素 |

**读代码的顺序**

1. [二值化](tools/threshold_image.py) 将亮度严格大于阈值的像素设成白色。先预测阈值 144 和 145 的结果，再分别运行验证。
2. [连通域测量](tools/measure_components.py) 把横、竖或对角相连的前景像素归入同一区域。跳过背景后按面积筛选，面积等于下限时保留。尝试把最小面积设为 29 和 30。面积只计算前景像素，外接框还包含中间的孔和四角的背景。图像左上角为原点，横向为 x，纵向为 y。没有标定时只报告像素单位。
3. [分割评估](tools/evaluate_mask.py) 比较面积过滤前的二值图与真实标注。TP 是正确识别的前景像素数，FP 是误报数，FN 是漏报数。IoU = TP / (TP + FP + FN)。即使两个垫片的像素都识别正确，只要它们碰在一起，计数仍可能出错。合成样图上的指标仅用于验证逻辑。

**在 Agent 中试用**　启动 `python main.py`，把下面两个占位符替换成同一次运行打印的路径。对话模式的数据范围见上文。

> 对黑底亮垫片原图「原图路径」按阈值 127 二值化，统计面积至少 100 像素的白色连通域，保存标注图。将二值图与「真实标注路径」比较，报告 IoU、误报和漏报像素数。

**换成实拍图**　固定手机，从正上方拍一组摆放分离的垫片。记录光线、间距和人工计数。用一批照片调参数，保留另一批照片做测试，记录逐图计数、绝对误差和失败原因。只有人工计数时只评估数量。评估分割还需要逐像素标注，不能用画框图代替。

## 离线串联多个工具

在项目根目录运行 `python`，将下面的代码粘贴到交互解释器中。选用一张 8 位图片，将 `sample.jpg` 改为真实路径。

```python
from agent import VisionAgent

agent = VisionAgent()
gray = agent.run_tool("gray_image", path=r"sample.jpg")
binary = agent.run_tool("threshold_image", path=gray["output_path"], threshold=150)
info = agent.run_tool("get_image_info", path=binary["output_path"])

print("灰度图", gray["output_path"])
print("二值图", binary["output_path"])
print("二值图信息", info)
```

最后一次调用会重新读取磁盘上的二值图。它的宽高应与灰度图一致，`channels` 为 `1`，`dtype` 为 `uint8`。若只需要二值图，可直接向 `threshold_image` 传入彩色原图，工具内部会先转灰度。

## 文档扫描

[教学脚本](examples/document_demo.py) 按步骤保存中间图和三种扫描件。样图的下边有阴影，演示时每边裁去 2%。[Agent 工具](tools/scan_document.py) 默认保留全页，仅保存选定模式的 PNG。两者共用轮廓筛选、角点排序和透视矫正代码。可以在项目根目录离线调用。

```python
from agent import VisionAgent

scan = VisionAgent().run_tool("scan_document", path="images/document.jpg",
                              mode="binary", trim_percent=2)
print(scan["output_path"])
```

拍摄时让平整的纸张四角入镜、占画面至少 10%，尽量让文字朝上。先在缩小图上找凸四边形，再回到原图按左上、右上、右下、左下的顺序矫正。输出宽高按较长的对边估算，不能据此推算实际纸张尺寸。其他大矩形也可能被选中。字迹很浅时先用灰度模式，靠边有内容时保留默认裁边值。

## 内置工具

| 工具 | 参数 | 功能与限制 |
| --- | --- | --- |
| [get_image_info](tools/image_info.py) | `path` | 返回宽度、高度、通道数和数据类型 |
| [scan_document](tools/scan_document.py) | `path`、`mode="binary"`、`max_size=1000`、`trim_percent=0` | 对 8 位照片进行单页扫描。模式可选 color、gray、binary。定位图最长边参数为 300～3000，每边可裁 0～5%。不含 OCR |
| [detect_objects](tools/detect_objects.py) | `path`、`conf_threshold=0.5`、`save_image=True` | 用本地 YOLO11n 检测目标并统计类别，需要 Ultralytics 和项目根目录的 `yolo11n.pt` |
| [describe_image](tools/describe_image.py) | `path`、可选的 `question` | 调用云端视觉模型描述场景、动作等，返回 `description` 和 `total_tokens` |
| [gray_image](tools/gray_image.py) | `path` | 另存单通道 PNG，忽略透明通道，可保留 8 位或 16 位无符号整数像素 |
| [threshold_image](tools/threshold_image.py) | `path`、`threshold=127` | 仅支持 `uint8`。阈值为 0～255 的整数，大于阈值的像素变为 255，等于或小于阈值的变为 0 |
| [measure_components](tools/measure_components.py) | `path`、`min_area=100`、`foreground="white"`、`save_image=False` | 测量单通道 8 位 0/255 图。统计全部保留区域，最多列出和标注最大的 50 个。暗目标用 `black` |
| [evaluate_mask](tools/evaluate_mask.py) | `path`、`reference_path`、`foreground="white"` | 预测图和真实标注须为对齐且同尺寸、同前景颜色的单通道 8 位 0/255 图。返回像素级精确率、召回率、IoU 和 F1，分母为零时返回 `null` |
| [get_current_time](tools/current_time.py) | 无 | 返回电脑当前的本地日期和时间 |
| [get_message_count](tools/history.py) | 无 | 统计全部聊天消息，用户问题与助手回复分别计数 |
| [search_messages](tools/history.py) | `keyword`、`limit=5` | 从新到旧查询历史消息，可返回 1～50 条 |

## 一次对话是怎样执行的

1. **启动和注册**　[main.py](main.py) 导入 [agent.py](agent.py) 时，[tool_registry.py](tool_registry.py) 先扫描工具模块。[工具装饰器](tools/__init__.py) 收集函数，`build_registry()` 生成本地函数表 `TOOL_REGISTRY` 和模型可读的描述列表 `TOOL_SCHEMAS`。
2. **接收任务**　`main()` 检查配置并创建 `VisionAgent`。用户输入交给 `agent.chat()`，再进入 `_run_agent_loop()`。模型收到[系统提示词](prompts.py)、最近对话、当前问题和工具描述。
3. **执行和反馈**　模型返回工具名和 JSON 参数后，`execute_tool()` 从注册表找到函数，校验参数并执行。结果以 `role="tool"` 返回模型。模型可以继续调用工具，也可以给出最终回答。
4. **保存对话**　获得有效回答后，[database.py](database.py) 的 `save_turn()` 把问题和最终回答写入 `vision_agent.db` 的 `message` 表。中间工具消息只在本轮使用。单独调用 `run_tool()` 不会新增对话记录。

在 [config.py](config.py) 中可以分别调整每个问题的决策轮数和模型能看到的历史消息数量。

| 配置 | 默认值 | 含义 |
| --- | --- | --- |
| `MAX_STEPS` | `5` | 每个问题最多请求模型 5 轮。前 4 轮可调用工具，最后一轮要求直接回答。一轮可以请求多个工具 |
| `HISTORY_TURNS` | `10` | 上下文最多保留最近 20 条历史消息。较早的消息仍在 SQLite 中，可用关键词搜索 |

## 添加自己的工具

下面用一个非视觉工具演示扩展方法。它根据生产总数和合格数量计算合格率。

### 1. 新建 `tools/calculate_yield.py`

```python
from typing import Annotated

from pydantic import Field

from tools import tool


@tool
def calculate_yield(
    total: Annotated[int, Field(gt=0, description="生产总数")],
    qualified: Annotated[int, Field(ge=0, description="合格产品数")],
) -> dict:
    """计算合格率（百分数）和不合格产品数量。"""
    if qualified > total:
        raise ValueError("合格产品数不能超过生产总数")
    return {
        "yield_percent": round(qualified / total * 100, 2),
        "defective": total - qualified,
    }
```

### 2. 验证注册与调用

保存文件并重新启动 Python 进程。下列命令会打印工具列表和计算结果，预期合格率为 `96.8`，不合格数量为 `32`。

```powershell
python -c "from tool_registry import TOOL_REGISTRY; print(list(TOOL_REGISTRY))"
python -c "from agent import VisionAgent; print(VisionAgent().run_tool('calculate_yield', total=1000, qualified=968))"
```

重新启动 `python main.py` 后，也可以问“生产了 1000 件产品，968 件合格，请调用工具计算合格率”。

### 3. 遵守工具约定

- **发现范围**　工具放在 `tools/` 第一层的公开 `.py` 文件中。扫描会跳过子包和以下划线开头的模块。模块导入时会执行顶层代码，示例和测试请放在 `if __name__ == "__main__":` 下。
- **名称和说明**　每个工具使用唯一的函数名和 `@tool`。文档字符串描述用途，类型注解、默认值和 `Field` 生成参数说明。注册表会严格检查类型，例如整数参数应传 `150`，字符串 `"150"` 会被拒绝。
- **返回值**　返回字符串或可转换成 JSON 的值。图像处理可复用 [read_image 和 save_png](tools/_image_io.py)，返回 `output_path` 让后续工具读取，避免直接返回 NumPy 数组。

## 测试与排查

```powershell
python -m unittest discover -s tests -v
```

测试无需调用云端 API。[图片理解测试](tests/test_describe_image.py) 使用模拟响应和临时图片，[目标检测测试](tests/test_detect_objects.py) 使用本地权重和 [test_model_cache.py](test_model_cache.py) 中的样图。也可参考 [工具注册测试](tests/test_registry.py) 和 [灰度图测试](tests/test_gray_image.py)。

| 现象 | 先检查这里 |
| --- | --- |
| 新工具没有显示 | 确认文件位于 `tools/` 第一层、文件名不以 `_` 开头、函数带有 `@tool`，然后重启程序 |
| 启动时提示配置不完整 | 确认三个 `DEEPSEEK_*` 变量均有值，检查系统环境变量和项目根目录下的 `.env` |
| 运行 `python -m tools.image_info` 只看到参数说明 | 这是该模块的演示入口。查询图片信息请用 `python agent.py "图片路径"` |
| 直接运行二值化模块时提示找不到图片 | 模块底部的演示使用了固定的本机路径。使用上面的 `run_tool()` 示例可指定自己的路径与阈值 |

[.gitignore](.gitignore) 已排除 `.env`、本地数据库和 `outputs/`。换电脑后需重新配置密钥并准备输入图片。
