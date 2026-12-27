"""默认连续检测 10 次。加 --demo 可单独运行三次阈值切换和缓存清除实验。"""

import argparse
from statistics import mean

from tools.detect_objects import _get_model, detect_objects

DEFAULT_PATH = (
    r"D:\BaiduNetdiskDownload\wider\WIDER_train\images\2--Demonstration"
    r"\2_Demonstration_Demonstration_Or_Protest_2_55.jpg"
)


def run_detections(path, thresholds):
    """在同一个 Python 进程中连续检测，记录每次的分阶段耗时。"""
    performance_list = []
    for i, conf in enumerate(thresholds, start=1):
        result = detect_objects(path=path, conf_threshold=conf)
        performance = result["performance"]
        performance_list.append(performance)

        print(f"第 {i} 次，阈值 {conf}，共 {result['total_count']} 个目标，"
              f"类别统计 {result['class_counts']}，耗时 {performance['total_ms']:.2f} ms")
        print("缓存信息：", _get_model.cache_info())

    return performance_list


def print_summary(performance_list):
    """单独展示首次调用，后续调用用于计算各阶段的平均耗时和占比。"""
    cold = performance_list[0]
    warm = performance_list[1:]
    average_total = mean(item["total_ms"] for item in warm)

    print(f"\n首次检测 {cold['total_ms']:.2f} ms，"
          f"后续 {len(warm)} 次平均 {average_total:.2f} ms")
    print("耗时单位为毫秒，平均值、最小值、最大值和占比均排除首次检测。")
    print("阶段                  首次       平均       最小       最大      占比")

    # 总耗时是所有阶段之和，不参加最耗时阶段的比较。
    stage_means = {}
    for key in cold:
        values = [item[key] for item in warm]
        average = mean(values)
        if key != "total_ms":
            stage_means[key] = average
        share = average / average_total if average_total else 0.0
        print(f"{key:<16} {cold[key]:10.4f} {average:10.4f} "
              f"{min(values):10.4f} {max(values):10.4f} {share:8.2%}")

    slowest = max(stage_means, key=stage_means.get)
    print(f"预热后最耗时的阶段为 {slowest}，平均 {stage_means[slowest]:.2f} ms")


def run_cache_demo(path):
    """改变阈值，验证复用模型时仍会根据新阈值重新检测。"""
    run_detections(path, [0.5, 0.99, 0.5])

    # 直接取模型也会增加缓存命中次数，单独演示以免影响基准测试。
    model1 = _get_model()
    model2 = _get_model()
    print("模型1的ID：", id(model1))
    print("模型2的ID：", id(model2))
    print("是否为同一个模型：", model1 is model2)

    print("清除前：", _get_model.cache_info())
    _get_model.cache_clear()
    print("清除后：", _get_model.cache_info())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="测试 YOLO 缓存和各阶段耗时")
    parser.add_argument("path", nargs="?", default=DEFAULT_PATH, help="待检测的图片路径")
    parser.add_argument("--demo", action="store_true", help="运行原来的三次阈值切换实验")
    args = parser.parse_args()

    try:
        if args.demo:
            run_cache_demo(args.path)
        else:
            # 同一张图片、同一阈值，第一次用于预热，其余九次用于统计。
            performance_list = run_detections(args.path, [0.5] * 10)
            print_summary(performance_list)
    except (ValueError, OSError) as error:
        parser.error(str(error))
