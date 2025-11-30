"""
HED (Holistically-Nested Edge Detection) 边缘检测器
基于 OpenCV DNN 模块实现

参考论文: Xie and Tu, 2015 "Holistically-Nested Edge Detection"
"""

import cv2
import numpy as np
import os


class CropLayer(object):
    """
    自定义裁剪层，用于 HED 网络
    在 OpenCV DNN 中使用时需要注册此层
    """

    def __init__(self, params, blobs):
        """
        初始化裁剪层

        Args:
            params: 层参数
            blobs: blob 数据
        """
        # 初始化裁剪的起始和结束坐标
        self.startX = 0
        self.startY = 0
        self.endX = 0
        self.endY = 0

    def getMemoryShapes(self, inputs):
        """
        计算输入体积的尺寸

        Args:
            inputs: 输入张量列表

        Returns:
            裁剪后的张量形状
        """
        # 裁剪层接收两个输入 - 需要裁剪第一个输入 blob
        # 以匹配第二个的形状，同时保持批次大小和通道数
        (inputShape, targetShape) = (inputs[0], inputs[1])
        (batchSize, numChannels) = (inputShape[0], inputShape[1])
        (H, W) = (targetShape[2], targetShape[3])

        # 计算裁剪的起始和结束坐标
        self.startX = int((inputShape[3] - targetShape[3]) / 2)
        self.startY = int((inputShape[2] - targetShape[2]) / 2)
        self.endX = self.startX + W
        self.endY = self.startY + H

        # 返回体积的形状（实际裁剪在前向传播时执行）
        return [[batchSize, numChannels, H, W]]

    def forward(self, inputs):
        """
        前向传播，执行实际的裁剪操作

        Args:
            inputs: 输入张量列表

        Returns:
            裁剪后的张量
        """
        # 使用派生的 (x, y) 坐标执行裁剪
        return [inputs[0][:, :, self.startY:self.endY,
                self.startX:self.endX]]


class HEDDetector:
    """
    HED (Holistically-Nested Edge Detection) 边缘检测器

    使用深度学习端到端检测图像边缘，相比 Canny 边缘检测：
    - 无需手动调整阈值参数
    - 更好地保留物体边界
    - 对光照变化更鲁棒
    """

    def __init__(self, model_dir="annotator/hed"):
        """
        初始化 HED 检测器

        Args:
            model_dir: HED 模型文件所在目录
                       目录中应包含:
                       - deploy.prototxt (网络结构)
                       - hed_pretrained_bsds.caffemodel (预训练权重)
        """
        self.model_dir = model_dir
        self.net = None
        self._load_model()

    def _load_model(self):
        """
        加载 HED Caffe 模型
        """
        try:
            # 构建模型文件路径
            protoPath = os.path.join(self.model_dir, "deploy.prototxt")
            modelPath = os.path.join(self.model_dir, "hed_pretrained_bsds.caffemodel")

            # 检查文件是否存在
            if not os.path.exists(protoPath):
                raise FileNotFoundError(f"未找到 prototxt 文件: {protoPath}")
            if not os.path.exists(modelPath):
                raise FileNotFoundError(f"未找到模型文件: {modelPath}")

            # 加载 Caffe 模型
            print(f"[HED] 正在加载模型...")
            self.net = cv2.dnn.readNetFromCaffe(protoPath, modelPath)

            # 注册自定义裁剪层
            cv2.dnn_registerLayer("Crop", CropLayer)

            print(f"[HED] ✅ 模型加载成功")

        except Exception as e:
            print(f"[HED] ❌ 模型加载失败: {e}")
            raise

    def __call__(self, image):
        """
        对输入图像执行 HED 边缘检测

        Args:
            image: 输入图像 (numpy array)
                   - BGR 格式 (OpenCV 标准格式)
                   - uint8 类型
                   - shape: (H, W, 3)

        Returns:
            edge_map: 边缘图 (numpy array)
                      - 灰度图像
                      - uint8 类型，范围 [0, 255]
                      - shape: (H, W)
        """
        if self.net is None:
            raise RuntimeError("HED 模型未正确加载")

        # 获取图像尺寸
        (H, W) = image.shape[:2]

        # 构建 blob（预处理图像）
        # - scalefactor=1.0: 不进行缩放
        # - mean: ImageNet 数据集的均值（BGR 顺序）
        # - swapRB=False: 保持 BGR 格式
        blob = cv2.dnn.blobFromImage(
            image,
            scalefactor=1.0,
            size=(W, H),
            mean=(104.00698793, 116.66876762, 122.67891434),
            swapRB=False,
            crop=False
        )

        # 前向传播
        self.net.setInput(blob)
        hed = self.net.forward()

        # 后处理
        # - hed 形状: (1, 1, H, W)
        # - 提取第一个批次和通道
        hed = hed[0, 0]

        # 调整大小以匹配原始图像（如果需要）
        if hed.shape != (H, W):
            hed = cv2.resize(hed, (W, H))

        # 归一化到 [0, 255] 并转换为 uint8
        hed = (255 * hed).astype("uint8")

        return hed

    def detect(self, image, threshold=None):
        """
        检测边缘并可选地应用阈值

        Args:
            image: 输入图像 (BGR, uint8)
            threshold: 可选的二值化阈值 (0-255)
                      如果为 None，返回原始边缘强度图
                      如果指定，返回二值边缘图

        Returns:
            edge_map: 边缘图 (灰度或二值)
        """
        # 获取原始边缘图
        edge_map = self(image)

        # 应用阈值（如果指定）
        if threshold is not None:
            _, edge_map = cv2.threshold(edge_map, threshold, 255, cv2.THRESH_BINARY)

        return edge_map


def apply_hed(image, model_dir="annotator/hed"):
    """
    便捷函数：对图像应用 HED 边缘检测

    Args:
        image: 输入图像 (BGR, uint8)
        model_dir: HED 模型目录

    Returns:
        edge_map: 边缘图 (灰度, uint8)
    """
    detector = HEDDetector(model_dir=model_dir)
    return detector(image)


# 测试代码
if __name__ == "__main__":
    import sys

    print("=" * 60)
    print("HED (Holistically-Nested Edge Detection) 测试")
    print("=" * 60)

    # 检查命令行参数
    if len(sys.argv) < 2:
        print("\n使用方法:")
        print(f"  python {sys.argv[0]} <图像路径> [模型目录]")
        print("\n示例:")
        print(f"  python {sys.argv[0]} test_imgs/dog.png")
        print(f"  python {sys.argv[0]} test_imgs/dog.png annotator/hed")
        sys.exit(1)

    image_path = sys.argv[1]
    model_dir = sys.argv[2] if len(sys.argv) > 2 else "annotator/hed"

    # 加载图像
    print(f"\n1. 加载图像: {image_path}")
    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ 无法加载图像: {image_path}")
        sys.exit(1)
    print(f"   ✅ 图像尺寸: {image.shape}")

    # 创建 HED 检测器
    print(f"\n2. 初始化 HED 检测器")
    print(f"   模型目录: {model_dir}")
    detector = HEDDetector(model_dir=model_dir)

    # 执行边缘检测
    print(f"\n3. 执行 HED 边缘检测...")
    edge_map = detector(image)
    print(f"   ✅ 边缘图尺寸: {edge_map.shape}")

    # 对比 Canny 边缘检测
    print(f"\n4. 对比 Canny 边缘检测...")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    canny = cv2.Canny(blurred, 30, 150)
    print(f"   ✅ Canny 边缘图尺寸: {canny.shape}")

    # 显示结果
    print(f"\n5. 显示结果...")
    cv2.imshow("Original Image", image)
    cv2.imshow("HED Edge Detection", edge_map)
    cv2.imshow("Canny Edge Detection", canny)

    print("\n按任意键关闭窗口...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # 保存结果
    output_path = image_path.replace(".", "_hed.")
    cv2.imwrite(output_path, edge_map)
    print(f"\n✅ HED 边缘图已保存: {output_path}")

    print("\n" + "=" * 60)
    print("测试完成！")
    print("=" * 60)
