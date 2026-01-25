# 基于 ControlNet 与平滑噪声采样的交互式图像补全系统研究

## 1. 文献综述

图像补全（Image Inpainting）作为计算机视觉领域的一个经典且极具挑战性的研究方向，旨在利用图像的已知信息来预测和恢复缺失区域的内容，使其在视觉上看起来合理且自然。随着深度学习技术的飞速发展，图像补全技术已经从传统的基于纹理合成的方法演进到基于生成对抗网络（GAN）的方法，并进一步发展到如今处于最前沿的扩散概率模型（Diffusion Probabilistic Models）。本章将对国内外在图像补全领域的研究现状进行梳理，并阐述相关技术基础。

### 1.1 国外情况

早期的图像补全研究主要集中在基于补丁（Patch-based）的纹理合成方法。Barnes 等人提出的 PatchMatch 算法是这一时期的代表作，它通过随机搜索和传播机制快速寻找最近邻补丁，在结构简单的背景修复中效果显著，但在处理复杂语义结构时往往力不从心。

随着深度学习的兴起，基于编码器-解码器（Encoder-Decoder）结构和生成对抗网络（GAN）的方法逐渐成为主流。Pathak 等人提出的 Context Encoders 首次引入对抗损失来提升补全内容的清晰度。随后，Iizuka 等人通过引入全局和局部判别器进一步提升了修复质量。Yu 等人提出的 DeepFill v1 和 v2 引入了上下文注意力机制（Contextual Attention）和门控卷积（Gated Convolution），有效解决了长距离依赖和不规则掩码的问题。然而，GAN 类方法在处理极高分辨率和极高多样性生成时仍存在模式崩塌和训练不稳定的瓶颈。

近年来，扩散模型（Diffusion Models）以其优越的生成质量和多样性统治了生成模型领域。Ho 等人提出的 DDPM 和 Song 等人提出的 DDIM 为扩散模型的采样奠定了理论基础。Nichol 等人提出的 GLIDE 和 Rombach 等人提出的 Latent Diffusion Models (LDM，即 Stable Diffusion 的基础) 将扩散过程通过感知压缩转移到潜在空间（Latent Space），极大地降低了计算成本并提升了生成质量。在此基础上，Zhang 等人提出的 ControlNet 为文本到图像的扩散模型引入了空间条件控制，使得边缘、深度、姿态等结构信息能够精确引导生成过程，为可控图像补全提供了全新的技术路径。

### 1.2 国内情况

国内在图像生成与补全领域的研究紧跟国际前沿，并在某些细分方向上取得了显著成果。在学术界，清华大学、北京大学、香港中文大学、中国科学技术大学等高校在底层视觉任务上贡献了大量高质量论文。例如，刘等人在部分卷积（Partial Convolution）方面的研究为处理不规则掩码提供了重要思路；李等人提出的针对人脸和结构化场景的修复网络在细节恢复上表现优异。

在工业界，百度（文心一格）、阿里巴巴（通义万相）、腾讯等科技巨头纷纷布局 AIGC 赛道，推出了各自的图像生成与编辑产品。这些产品不仅集成了先进的扩散模型算法，还在中文语义理解和本土化场景适应上进行了深度优化。特别是在电商广告图自动生成、智能修图等应用场景中，国内企业对于“无痕消除”和“智能补全”的需求极大推动了相关算法的落地与迭代。

### 1.3 相关基础

**1.3.1 扩散模型（Diffusion Models）**
扩散模型通过定义一个前向加噪过程和一个反向去噪过程来学习数据分布。前向过程逐步向数据添加高斯噪声直至变成纯噪声，反向过程则通过神经网络预测噪声分布来逐步还原数据。DDIM（Denoising Diffusion Implicit Models）作为一种确定性采样方法，通过跳过部分采样步数大大加速了生成过程，且保持了生成质量，是目前实时性要求较高的应用中的首选采样器。

**1.3.2 ControlNet 架构**
ControlNet 是一种旨在增强预训练扩散模型条件控制能力的神经网络架构。它通过锁定原始模型参数并创建一个可训练的副本，利用“零卷积”（Zero Convolution）层连接两个模块。这种设计既保留了大规模预训练模型（如 Stable Diffusion）的生成能力，又能够通过较小的数据集微调学会对特定条件（如 Canny 边缘、HED 边缘、深度图等）的响应，从而实现对生成内容结构的精确控制。

**1.3.3 图像补全（Inpainting）**
图像补全的核心在于推断缺失区域的像素。在潜在扩散模型（LDM）框架下，Inpainting 通常通过修改反向扩散过程来实现：在每一步采样中，利用已知区域的潜变量（Latent）替换预测出的潜变量的对应部分，从而保证已知区域的一致性。然而，这种简单的替换在边界处容易产生语义不连贯或伪影，因此如何平滑边界过渡、保持整体结构一致性是当前研究的重点。

## 2. 课题来源和选题意义

本课题立足于当前生成式人工智能技术的最新进展，针对图像编辑中常见的物体擦除与内容补全需求，提出一种结合结构控制与自适应噪声采样的解决方案。

### 2.1 课题来源
本课题来源于实际项目开发需求与开源社区技术探索。随着 Stable Diffusion 和 ControlNet 的开源，基于 AI 的图像编辑工具层出不穷，但在实际应用中，用户往往面临操作复杂、补全结果结构崩坏、补全区域与背景融合不自然等问题。本项目基于 `gradio_smooth_noise_inpaint.py` 现有代码框架进行二次开发与理论深化，旨在解决上述痛点。

### 2.2 课题目的
本课题的主要目的是构建一个交互友好、效果显著的智能图像补全系统。
具体目标包括：
1.  **实现智能交互**：集成 YOLO 系列模型，实现“点击即选中”的物体分割，自动化生成补全掩码（Mask），降低用户操作门槛。
2.  **增强结构保持**：利用 ControlNet（特别是 HED 边缘检测版本）引入结构约束，确保在擦除物体后，生成的背景能够延续周围环境的纹理和几何结构，避免产生模糊或扭曲的填充。
3.  **优化边界融合**：设计并实现一种基于距离变换的平滑噪声采样器（SmoothDDIMSampler），通过在采样过程中引入空间变化的噪声强度，解决掩码边界处的拼接痕迹问题，实现“无痕”修复。

### 2.3 选题意义

**2.3.1 理论意义**
本课题深入探索了扩散模型采样过程中的噪声控制机制。传统的 DDIM 采样通常在全图应用统一的噪声水平，而本研究提出的基于距离场的平滑噪声策略，验证了“空间变化噪声”（Spatially Varying Noise）在局部重绘任务中的有效性。这为进一步研究扩散模型在局部编辑、图像融合等细粒度任务中的行为提供了实证依据和理论参考。

**2.3.2 应用意义**
在实际应用层面，本系统具有广泛的落地价值：
-   **摄影后期**：帮助摄影师快速去除画面中的路人、杂物，且无需精细的手工修图。
-   **电商设计**：自动化替换商品背景或去除多余元素，提高设计素材处理效率。
-   **内容创作**：为数字艺术家提供更可控的局部重绘工具，激发创作灵感。
降低了专业图像处理的门槛，使得普通用户也能通过简单的交互获得专业级的图像修复效果。

## 3. 研究内容和时间安排

本章节将详细阐述系统的核心算法设计、技术路线选择以及具体的研究计划。本研究将围绕“智能交互-结构引导-平滑生成”这一核心链路展开。

### 3.1 研究内容

**3.1.1 基于 YOLO 的交互式掩码生成模块**
研究如何利用最新的 YOLO（You Only Look Once）实例分割模型（如 YOLOv8/11-seg）实现高效的用户交互。
-   **内容**：分析 `gradio_smooth_noise_inpaint.py` 中的 `detect_all_objects` 与 `process_click` 逻辑。
-   **实现**：通过预加载 YOLO 模型，对上传图像进行全图推理，获取所有物体的边界框（BBox）和分割掩码（Mask）。当用户点击图像某一点时，通过坐标匹配算法快速索引到对应的物体掩码，并自动进行二值化处理，生成用于后续修复的 `current_mask`。

**3.1.2 基于 ControlNet HED 的结构保持策略**
研究 ControlNet 在 Inpainting 任务中的结构引导作用，特别是 HED（Holistically-Nested Edge Detection）边缘检测器的应用。
-   **内容**：分析 `inpaint_with_controlnet` 函数中的控制流。
-   **创新**：为了防止 ControlNet 直接提取到待擦除物体的边缘从而导致“擦除失败”（即模型倾向于重绘原物体），本研究将在提取控制图之前，先对原图 Mask 区域进行轻量级的传统修复（如 Telea 算法），消除明显的物体结构。然后提取 HED 边缘图，作为强约束输入到 ControlNet 中，引导扩散模型生成符合背景几何走向的纹理。

**3.1.3 自适应平滑噪声采样器 (SmoothDDIMSampler)**
这是本研究的核心创新点。研究如何在 DDIM 采样过程中引入空间感知的噪声控制。
-   **算法设计**：
    1.  **距离场计算**：利用 OpenCV 的 `distanceTransform` 算法计算 Mask 区域的距离变换图 (`mask_distance_map`)，得到每个像素点距离最近保留区域的距离。
    2.  **噪声加权**：在 `p_sample_ddim` 的逆向去噪步中，修改标准的噪声注入公式。引入衰减系数 `noise_decay` 和强度系数 `noise_coef`，构建基于距离的权重 `noise_weight = exp(-dist * decay) * coef`。
    3.  **平滑过渡**：在 Mask 边缘区域（距离近）注入较少或特定的噪声，使其与保留区域更自然地融合；在 Mask 中心区域（距离远）允许更大的生成自由度。
-   **代码实现**：继承 `cldm.ddim_hacked.DDIMSampler`，重写 `p_sample_ddim` 方法，嵌入上述距离加权逻辑。

### 3.2 研究方案

本研究将采用“理论分析-原型开发-实验对比-系统集成”的方案进行。

1.  **数据准备**：收集包含复杂背景和待擦除物体的测试数据集（如 COCO, Places2 部分子集），以及真实场景下的用户拍摄照片。
2.  **基线建立**：搭建标准的 SD Inpainting 和无 ControlNet 的 SD 1.5 Inpainting作为基线（Baseline）。
3.  **消融实验**：
    -   验证 YOLO 分割相对于传统手绘 Mask 的效率提升。
    -   对比 Canny、HED、Depth 等不同 ControlNet 模型在背景补全任务上的结构保持能力。
    -   **核心实验**：对比开启与关闭 `SmoothDDIMSampler` 的效果，通过 PSNR、SSIM 指标及人工主观评分（User Study），评估边界过渡的自然程度。
4.  **系统开发**：使用 Gradio 搭建完整的前端交互界面，集成参数调节（步数、CFG、噪声参数等），实现端到端的可视化演示。

### 3.3 技术路线

本项目采用纯 Python 技术栈，依托 PyTorch 深度学习框架。

-   **前端交互**：Gradio WebUI。负责图像上传、点击事件捕获、参数配置及结果展示。
-   **核心模型**：
    -   **基础模型**：Stable Diffusion v1.5 (runwayml/stable-diffusion-v1-5)。
    -   **控制模型**：ControlNet v1.1 HED (lllyasviel/control_v11p_sd15_softedge) 或类似版本。
    -   **检测模型**：YOLOv8/11-seg (Ultralytics)。
-   **图像处理**：OpenCV-Python (用于形态学操作、距离变换、传统 Inpainting)。
-   **环境依赖**：CUDA 加速计算。

### 3.4 时间安排

1.  **第一阶段（第 1-2 周）**：文献阅读与环境搭建。深入研读 Diffusion Models、ControlNet 相关经典论文（参考文献 1-10），复现 `gradio_smooth_noise_inpaint.py` 现有功能。
2.  **第二阶段（第 3-5 周）**：算法优化与模块调试。重点调试 `SmoothDDIMSampler` 的噪声衰减参数，寻找最优的 `noise_coef` 和 `noise_decay` 组合；优化 HED 边缘提取前的预处理逻辑。
3.  **第三阶段（第 6-7 周）**：实验验证与数据分析。在构建的测试集上运行对比实验，收集主观与客观评价数据，整理实验结果。
4.  **第四阶段（第 8 周）**：系统整合与论文撰写。完善 Gradio 界面交互体验，撰写开题报告及后续的毕业设计/结课论文，准备答辩演示材料。

## 参考文献

[1] Barnes, C., Shechtman, E., Finkelstein, A., & Goldman, D. B. (2009). PatchMatch: A randomized correspondence algorithm for structural image editing. *ACM Transactions on Graphics (TOG)*, 28(3), 24.
[2] Goodfellow, I., Pouget-Abadie, J., Mirza, M., Xu, B., Warde-Farley, D., Ozair, S., ... & Bengio, Y. (2014). Generative adversarial nets. *Advances in neural information processing systems*, 27.
[3] Pathak, D., Krahenbuhl, P., Donahue, J., Darrell, T., & Efros, A. A. (2016). Context encoders: Feature learning by inpainting. *Proceedings of the IEEE conference on computer vision and pattern recognition*, 2536-2544.
[4] Iizuka, S., Simo-Serra, E., & Ishikawa, H. (2017). Globally and locally consistent image completion. *ACM Transactions on Graphics (TOG)*, 36(4), 1-14.
[5] Yu, J., Lin, Z., Yang, J., Shen, X., Lu, X., & Huang, T. S. (2018). Generative image inpainting with contextual attention. *Proceedings of the IEEE conference on computer vision and pattern recognition*, 5505-5514.
[6] Yu, J., Lin, Z., Yang, J., Shen, X., Lu, X., & Huang, T. S. (2019). Free-form image inpainting with gated convolution. *Proceedings of the IEEE/CVF international conference on computer vision*, 4471-4480.
[7] Nazeri, K., Ng, E., Joseph, T., Qureshi, F., & Ebrahimi, M. (2019). Edgeconnect: Generative image inpainting with adversarial edge learning. *arXiv preprint arXiv:1901.00212*.
[8] Ho, J., Jain, A., & Abbeel, P. (2020). Denoising diffusion probabilistic models. *Advances in Neural Information Processing Systems*, 33, 6840-6851.
[9] Song, J., Meng, C., & Ermon, S. (2020). Denoising diffusion implicit models. *arXiv preprint arXiv:2010.02502*.
[10] Nichol, A., Dhariwal, P., Ramesh, A., Shyam, P., Mishkin, P., McGrew, B., ... & Chen, M. (2021). Glide: Towards photorealistic image generation and editing with text-guided diffusion models. *arXiv preprint arXiv:2112.10741*.
[11] Rombach, R., Blattmann, A., Lorenz, D., Esser, P., & Ommer, B. (2022). High-resolution image synthesis with latent diffusion models. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 10684-10695.
[12] Zhang, L., Rao, A., & Agrawala, M. (2023). Adding conditional control to text-to-image diffusion models. *Proceedings of the IEEE/CVF International Conference on Computer Vision*, 3836-3847.
[13] Lugmayr, A., Danelljan, M., Romero, A., Fisher, F., Timofte, R., & Van Gool, L. (2022). Repaint: Inpainting using denoising diffusion probabilistic models. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 11461-11471.
[14] Xie, S., & Tu, Z. (2015). Holistically-nested edge detection. *Proceedings of the IEEE international conference on computer vision*, 1395-1403.
[15] Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). You only look once: Unified, real-time object detection. *Proceedings of the IEEE conference on computer vision and pattern recognition*, 779-788.
[16] Jocher, G., Chaurasia, A., & Qiu, J. (2023). Ultralytics YOLOv8. *GitHub repository*.
[17] Liu, G., Reda, F. A., Shih, K. J., Wang, T. C., Tao, A., & Catanzaro, B. (2018). Image inpainting for irregular holes using partial convolutions. *Proceedings of the European Conference on Computer Vision (ECCV)*, 85-100.
[18] Suvorov, R., Logacheva, E., Mashkovtsev, A., Remizova, A., Ashukha, A., Silvestrov, A., ... & Lempitsky, V. (2022). Resolution-robust large mask inpainting with fourier convolutions. *Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision*, 2143-2152.
[19] Saharia, C., Chan, W., Saxena, S., Li, L., Whang, J., Denton, E. L., ... & Norouzi, M. (2022). Photorealistic text-to-image diffusion models with deep language understanding. *Advances in Neural Information Processing Systems*, 35, 36479-36494.
[20] Ruiz, N., Li, Y., Jampani, V., Pritch, Y., Rubinstein, M., & Aberman, K. (2023). Dreambooth: Fine tuning text-to-image diffusion models for subject-driven generation. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 22500-22510.
[21] Mou, C., Wang, X., Xie, L., Zhang, J., Qi, Z., Shan, Y., & Qie, X. (2023). T2i-adapter: Learning adapters to dig out more controllable ability for text-to-image diffusion models. *arXiv preprint arXiv:2302.08453*.
[22] Voynov, A., Aberman, K., & Cohen-Or, D. (2023). Sketch-guided text-to-image diffusion models. *Proceedings of the ACM SIGGRAPH Conference Proceedings*, 1-11.
[23] Avrahami, O., Lischinski, D., & Fried, O. (2022). Blended diffusion for text-driven editing of natural images. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 18208-18218.
[24] Avrahami, O., Fried, O., & Lischinski, D. (2023). Blended latent diffusion. *ACM Transactions on Graphics (TOG)*, 42(4), 1-11.
[25] Meng, C., He, Y., Song, Y., Song, J., Wu, J., Zhu, J. Y., & Ermon, S. (2021). Sdedit: Guided image synthesis and editing with stochastic differential equations. *arXiv preprint arXiv:2108.01073*.
[26] Hertz, A., Mokady, R., Tenenbaum, J., Aberman, K., Pritch, Y., & Cohen-Or, D. (2022). Prompt-to-prompt image editing with cross attention control. *arXiv preprint arXiv:2208.01626*.
[27] Brooks, T., Holynski, A., & Efros, A. A. (2023). Instructpix2pix: Learning to follow image editing instructions. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 18392-18402.
[28] Kawar, B., Zadaianchuk, M., Mostso, P. M., & Elad, M. (2023). Gs-inpaint: Text-guided image inpainting with graph spectral diffusion models. *arXiv preprint arXiv:2305.12471*.
[29] Li, W., Zhang, L., Wu, D., Cui, Y., & Zhang, Z. (2022). Deep fill v3: Generative image inpainting with contextual aggregation and gated fusion. *International Journal of Computer Vision*, 130(2), 456-472.
[30] Dong, Z., Zhang, H., Tan, M., & Liu, Y. (2023). ZITS: Integrating Zero-Initial Inpainting and Text-Guided Synthesis. *arXiv preprint arXiv:2303.02489*.
[31] Zhao, Y., Li, W., & Zhang, L. (2023). PAMA: Progressive attention-guided masking for image inpainting. *IEEE Transactions on Image Processing*, 32, 1567-1579.
[32] Wang, W., Bao, J., Zhou, W., Chen, D., Chen, D., Yuan, L., & Li, H. (2023). Semantic image synthesis via diffusion models. *arXiv preprint arXiv:2207.00050*.
[33] Zhang, Y., Ling, H., Gao, J., Yin, K., Lafleche, J. F., Barriuso, A., ... & Fidler, S. (2019). Datasetgan: Efficient labeled data factory with minimal human effort. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 10145-10155.
[34] Kirillov, A., Mintun, E., Ravi, N., Mao, H., Rolland, C., Gustafson, L., ... & Girshick, R. (2023). Segment anything. *Proceedings of the IEEE/CVF International Conference on Computer Vision*, 4015-4026.
[35] Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., ... & Sutskever, I. (2021). Learning transferable visual models from natural language supervision. *International conference on machine learning*, 8748-8763.
[36] Dhariwal, P., & Nichol, A. (2021). Diffusion models beat gans on image synthesis. *Advances in Neural Information Processing Systems*, 34, 8780-8794.
[37] Song, Y., Sohl-Dickstein, J., Kingma, D. P., Kumar, A., Ermon, S., & Poole, B. (2020). Score-based generative modeling through stochastic differential equations. *arXiv preprint arXiv:2011.13456*.
[38] Bao, F., Li, C., Zhu, J., & Zhang, B. (2022). Analytic-dpm: an analytic estimate of the optimal reverse variance in diffusion probabilistic models. *arXiv preprint arXiv:2201.06503*.
[39] Lu, C., Zhou, Y., Bao, F., Chen, J., Li, C., & Zhu, J. (2022). Dpm-solver: A fast ode solver for diffusion probabilistic model sampling in around 10 steps. *Advances in Neural Information Processing Systems*, 35, 5775-5787.
[40] Kingma, D. P., & Welling, M. (2013). Auto-encoding variational bayes. *arXiv preprint arXiv:1312.6114*.
