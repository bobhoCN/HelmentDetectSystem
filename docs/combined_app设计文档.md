# CanMV K230 工地安全管理系统 - 开发板端设计文档

## 一、项目概述

### 1.1 项目简介

本文档描述基于 CanMV K230 开发板的工地安全管理系统核心代码 `combined_app.py` 的设计与实现。该系统集成了人脸识别、头盔检测、人脸注册和相机拍照四大核心功能，通过触摸屏幕实现人机交互。

### 1.2 代码来源

| 源程序 | 功能 | 合并方式 |
|--------|------|----------|
| helmet_time.py | 头盔检测与时间统计 | 核心逻辑保留 |
| sim_cam.py | 相机拍照功能 | 改造后合并 |
| face_regis.py | 人脸注册功能 | 改造后合并 |

### 1.3 技术栈

| 层级 | 技术方案 | 说明 |
|------|----------|------|
| 开发框架 | CanMV K230 SDK | 基于 K210/K230 芯片的 AI 开发框架 |
| AI 模型 | nncase_runtime | 神经网络推理运行时 |
| 图像处理 | ulab.numpy / image | 图像数据处理 |
| 硬件接口 | media.sensor / media.display / machine | 摄像头、显示、触摸控制 |
| 编程语言 | MicroPython | 适用于嵌入式设备的 Python |

---

## 二、系统架构设计

### 2.1 整体架构

```
┌─────────────────────────────────────────────────────────────────┐
│                      combined_app.py                            │
│                                                                 │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │                     主程序入口                             │  │
│  │  - 模型初始化                                              │  │
│  │  - 主循环 (人脸识别 + 头盔检测)                            │  │
│  │  - 触摸分区处理 (左:相机 / 右:注册)                        │  │
│  └───────────────────────────────────────────────────────────┘  │
│                            │                                    │
│  ┌──────────────────────────┼──────────────────────────┐       │
│  │                          │                          │       │
│  ▼                          ▼                          ▼       │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐     │
│  │ 相机模式      │    │ 检测模式      │    │ 注册模式      │     │
│  │ run_camera_  │    │ 人脸检测      │    │ FaceRegistra│     │
│  │ mode()       │    │ 头盔检测      │    │ tion()       │     │
│  │ - 拍照       │    │ 结果显示      │    │ - 特征提取    │     │
│  │ - 九宫格UI   │    │ - 时间统计    │    │ - 特征存储    │     │
│  └──────────────┘    └──────────────┘    └──────────────┘     │
│                            │                                    │
│  ┌──────────────────────────┼──────────────────────────┐       │
│  │                          │                          │       │
│  ▼                          ▼                          ▼       │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐     │
│  │ FaceDetApp   │    │ FaceRecogni- │    │ FaceRegistra-│     │
│  │ (人脸检测AI)  │    │ tion         │    │ tionApp      │     │
│  │              │    │ (人脸识别+DB) │    │ (特征提取AI)  │     │
│  └──────────────┘    └──────────────┘    └──────────────┘     │
│                                                                 │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │                     YOLOv8 (头盔检测)                      │  │
│  └───────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 文件结构

```
combined_app.py
├── 模块导入区域 (1-24行)
├── 公共类定义
│   ├── FaceDetApp          # 人脸检测任务类
│   ├── FaceRegistrationApp # 人脸注册特征提取类
│   ├── FaceRecognition     # 人脸识别类（含数据库）
│   └── FaceRegistration    # 人脸注册流程类
├── 工具函数
│   ├── parse_name_from_recg() # 解析识别结果
│   ├── scale_rect()           # 缩放矩形坐标
│   ├── expand_face_box()      # 扩展人脸区域
│   ├── point_in_box()         # 点在框内判断
│   └── get_helmet_status()    # 获取头盔状态
├── HelmetTimeTracker      # 头盔佩戴时间统计类
├── 相机功能
│   ├── 常量定义 (屏幕分辨率、九宫格、路径)
│   ├── take_photo()       # 拍照保存
│   └── run_camera_mode()  # 相机模式主函数
├── 注册功能
│   └── run_registration_mode() # 人脸注册主函数
└── 主程序 (if __name__ == "__main__")
    ├── 模型配置
    ├── 初始化
    └── 主循环
```

---

## 三、核心类设计

### 3.1 FaceDetApp（人脸检测任务类）

**文件位置**：第 31-103 行

**功能描述**：基于 AI 模型实现人脸检测，返回人脸 bounding box 和 5 个关键点坐标。

**类图**：

```
FaceDetApp
├── 继承自: AIBase
├── 属性:
│   ├── kmodel_path         # 模型路径
│   ├── model_input_size    # 模型输入尺寸 [320, 320]
│   ├── confidence_threshold # 置信度阈值 0.25
│   ├── nms_threshold       # NMS阈值 0.3
│   ├── anchors             # 先验框数据
│   └── ai2d                # AI2D 预处理器
└── 方法:
    ├── __init__()          # 初始化
    ├── config_preprocess() # 配置预处理
    ├── postprocess()       # 后处理（人脸检测后处理）
    └── get_pad_param()     # 计算填充参数
```

**核心代码片段**：

```python
class FaceDetApp(AIBase):
    def postprocess(self, results):
        res = aidemo.face_det_post_process(
            self.confidence_threshold,
            self.nms_threshold,
            self.model_input_size[0],
            self.anchors,
            self.image_size,
            results,
        )
        # 返回 [检测框, 关键点]
        return res[0], res[1]
```

### 3.2 FaceRegistrationApp（人脸注册特征提取类）

**文件位置**：第 107-253 行

**功能描述**：对人脸图像进行仿射变换和对齐，提取 128 维特征向量。

**类图**：

```
FaceRegistrationApp
├── 继承自: AIBase
├── 属性:
│   ├── kmodel_path         # 模型路径
│   ├── model_input_size    # 模型输入尺寸 [112, 112]
│   ├── umeyama_args_112    # Umeyama 对齐参数
│   └── ai2d                # AI2D 预处理器（含仿射变换）
└── 方法:
    ├── __init__()          # 初始化
    ├── config_preprocess() # 配置预处理（仿射变换）
    ├── postprocess()       # 后处理（提取特征向量）
    ├── svd22()             # SVD 分解
    ├── image_umeyama_112() # 人脸对齐算法
    └── get_affine_matrix() # 计算仿射矩阵
```

**核心算法**：

```python
def image_umeyama_112(self, src):
    """使用 Umeyama 算法将人脸对齐到 112x112 标准模板"""
    # 基于 5 个关键点计算仿射变换矩阵
    # 将任意角度的人脸对齐到标准位置
```

### 3.3 FaceRecognition（人脸识别类）

**文件位置**：第 259-362 行

**功能描述**：整合人脸检测和特征提取，实现人脸识别和数据库搜索功能。

**类图**：

```
FaceRecognition
├── 属性:
│   ├── face_det            # FaceDetApp 实例
│   ├── face_reg            # FaceRegistrationApp 实例
│   ├── database_dir        # 特征数据库目录
│   ├── db_name[]           # 已注册用户名称列表
│   ├── db_data[]           # 已注册特征向量列表
│   ├── feature_num         # 特征维度 128
│   ├── max_register_face   # 最大注册数 100
│   └── face_recognition_threshold # 识别阈值 0.75
└── 方法:
    ├── __init__()          # 初始化（加载数据库）
    ├── run()               # 执行人脸识别
    ├── database_init()     # 初始化数据库
    ├── database_reset()    # 重置数据库
    └── database_search()   # 特征匹配搜索
```

**数据库格式**：

| 文件格式 | 存储内容 | 文件位置 |
|----------|----------|----------|
| .bin 二进制 | 128 维 float32 特征向量 | `/sdcard/examples/utils/db/` |
| 文件命名 | `{photo_name}.bin` 如 `usr1.bin` | - |

**特征匹配算法**：

```python
def database_search(self, feature):
    # 1. 特征归一化
    feature /= np.linalg.norm(feature)
    # 2. 余弦相似度计算 (转换为 [0,1] 范围)
    v_score = np.dot(feature, db_feature) / 2 + 0.5
    # 3. 阈值判断
    if v_score > self.face_recognition_threshold:
        return "name: {}, score:{}".format(self.db_name[v_id], v_score_max)
```

### 3.4 FaceRegistration（人脸注册流程类）

**文件位置**：第 368-434 行

**功能描述**：处理人脸注册流程，将照片转换为特征向量并保存。

**类图**：

```
FaceRegistration
├── 属性:
│   ├── face_det            # FaceDetApp 实例
│   ├── face_reg            # FaceRegistrationApp 实例
│   └── database_dir        # 特征保存目录
└── 方法:
    ├── __init__()          # 初始化
    ├── run()               # 执行注册流程
    └── image2rgb888array() # 图像格式转换
```

**注册流程**：

```
输入照片 (db_img/usr1.jpg)
        ↓
人脸检测 (FaceDetApp)
        ↓
人脸对齐 (FaceRegistrationApp + Umeyama)
        ↓
特征提取 (FaceRegistrationApp)
        ↓
保存特征 (db/usr1.bin)
```

### 3.5 HelmetTimeTracker（头盔佩戴时间统计类）

**文件位置**：第 525-565 行

**功能描述**：统计每个人员的头盔佩戴时长和未佩戴时长。

**状态记录**：

```python
{
    "helmet_ms": 0,      # 佩戴头盔的毫秒数
    "no_helmet_ms": 0,   # 未佩戴头盔的毫秒数
    "last_ts": None,     # 上次更新时间戳
    "last_status": "unknown"  # 上次状态
}
```

**输出格式**：

```
status:helmet on:10.5s off:2.3s
```

---

## 四、功能模块详解

### 4.1 相机拍照模块

**文件位置**：第 568-839 行

#### 4.1.1 屏幕分区

```
屏幕分辨率: 800 x 480
┌─────────────────┬─────────────────┐
│     左半屏       │     右半屏       │
│   相机模式       │   人脸注册       │
│   (x < 400)     │   (x >= 400)    │
└─────────────────┴─────────────────┘
```

#### 4.1.2 九宫格触摸区域

```
X_LINES = [266, 532]  # 垂直分割线
Y_LINES = [160, 320]  # 水平分割线

┌─────────┬─────────┬─────────┐
│ (0,0)   │ (1,0)   │ (2,0)   │  ← 上方中央: 对焦
│ 角落    │         │  角落   │
├─────────┼─────────┼─────────┤
│ (0,1)   │ (1,1)   │ (2,1)   │
│         │ 中心    │         │  ← 中心: 拍照
├─────────┼─────────┼─────────┤
│ (0,2)   │ (1,2)   │ (2,2)   │
│ 角落    │ 下方中央 │  角落   │  ← 下方中央: 返回
└─────────┴─────────┴─────────┘
```

#### 4.1.3 拍照流程

```python
def take_photo():
    # 1. LED 指示灯亮起
    photo_led.on()
    # 2. 显示 "Steady..." 提示
    # 3. 等待 1 秒稳定画面
    # 4. 获取帧数据
    frame_data = pl.get_frame()
    # 5. 格式转换 (CHW -> HWC)
    # 6. 保存为 JPG 文件
    img_save.save(filename, quality=90)
    # 7. 显示 "Capture Photo"
```

#### 4.1.4 照片存储

| 项目 | 值 |
|------|-----|
| 存储目录 | `/sdcard/examples/utils/db_img/` |
| 文件命名 | `usr{N}.jpg` 如 `usr1.jpg`, `usr2.jpg` |
| 格式 | RGB565 JPEG |
| 质量 | 90% |

### 4.2 人脸注册模块

**文件位置**：第 842-960 行

#### 4.2.1 注册流程

```
用户触摸右半屏
        ↓
显示 "Boosting Face Register"
        ↓
初始化 FaceRegistration
        ↓
读取 db_img/ 目录下所有 .jpg 文件
        ↓
逐个处理:
  - 显示进度 "Progress: 1/5"
  - 人脸检测
  - 人脸对齐
  - 特征提取
  - 保存为 .bin 文件
        ↓
显示 "Register Completed"
        ↓
显示 "Rebooting..." 并重启
```

#### 4.2.2 数据流程图

```
db_img/usr1.jpg  ──→ FaceDetApp ──→ 人脸框 + 关键点
                                         │
                                         ▼
db_img/usr1.jpg  ──→ FaceRegistrationApp ──→ 仿射变换 ──→ 对齐人脸
                                         │
                                         ▼
                                   特征提取 (128维)
                                         │
                                         ▼
                                   db/usr1.bin (二进制)
```

### 4.3 人脸识别与头盔检测模块

**文件位置**：第 1049-1151 行（主循环）

#### 4.3.1 主循环流程

```python
while True:
    # 1. 触摸检测
    points = tp.read(1)
    for point in points:
        if point.event == TOUCH.EVENT_DOWN:
            if point.x < SCREEN_WIDTH // 2:
                run_camera_mode(pl)      # 左半屏: 相机模式
            else:
                run_registration_mode()  # 右半屏: 注册模式

    # 2. 获取帧数据
    img = pl.get_frame()

    # 3. 人脸识别
    det_boxes, recg_res = fr.run(img)

    # 4. 头盔检测
    helmet_res = yolo.run(img)

    # 5. 结果显示
    for i, det in enumerate(det_boxes):
        # 绘制人脸框
        # 显示人员姓名
        # 获取头盔状态
        # 更新时间统计
        # 显示状态文字
```

#### 4.3.2 头盔检测逻辑

```python
def get_helmet_status():
    # 1. 扩展人脸区域 (头部位置)
    head_box = expand_face_box(face_box_disp, display_size)

    # 2. 遍历 YOLO 检测结果
    for i in range(len(dets)):
        # 3. 判断检测框中心是否在人脸区域内
        cx, cy = dets[i][0] + w//2, dets[i][1] + h//2
        if point_in_box(cx, cy, head_box):
            # 4. 判断是 helmet 还是 no_helmet
            if cls_id == helmet_id:
                found_helmet = True
            elif cls_id == no_helmet_id:
                found_no_helmet = True

    # 5. 返回状态
    if found_helmet: return "helmet"
    if found_no_helmet: return "no_helmet"
    return "unknown"
```

#### 4.3.3 显示颜色规范

| 状态 | 颜色 (RGBA) | 说明 |
|------|-------------|------|
| helmet | (0, 255, 0, 255) | 绿色 - 正常 |
| no_helmet | (255, 0, 0, 255) | 红色 - 违规 |
| unknown | (255, 255, 0, 255) | 黄色 - 未知 |

---

## 五、AI 模型配置

### 5.1 模型列表

| 模型名称 | 文件路径 | 输入尺寸 | 功能 |
|----------|----------|----------|------|
| 人脸检测 | `/sdcard/examples/kmodel/face_detection_320.kmodel` | 320x320 | 人脸检测 + 5点关键点 |
| 人脸注册 | `/sdcard/examples/kmodel/face_recognition.kmodel` | 112x112 | 128维特征提取 |
| 头盔检测 | `/sdcard/examples/kmodel/best.kmodel` | 320x320 | helmet/no_helmet 分类 |

### 5.2 模型参数

```python
# 人脸检测参数
face_det_input_size = [320, 320]
face_confidence_threshold = 0.5
face_nms_threshold = 0.2

# 人脸识别参数
face_reg_input_size = [112, 112]
face_recognition_threshold = 0.75  # 低于此值视为 unknown

# 头盔检测参数
helmet_input_size = [320, 320]
helmet_labels = ["helmet", "no_helmet"]
helmet_conf_threshold = 0.5
helmet_nms_threshold = 0.45
```

### 5.3 辅助数据

| 文件 | 路径 | 用途 |
|------|------|------|
| 先验框数据 | `/sdcard/examples/utils/prior_data_320.bin` | 人脸检测 NMS |
| 人脸特征库 | `/sdcard/examples/utils/db/*.bin` | 已注册特征 |
| 注册照片 | `/sdcard/examples/utils/db_img/*.jpg` | 待注册照片 |

---

## 六、数据存储设计

### 6.1 文件存储结构

```
/sdcard/examples/utils/
├── db/                      # 人脸特征数据库
│   ├── usr1.bin             # usr1 的 128维特征向量 (二进制)
│   ├── usr2.bin
│   └── ...
│
├── db_img/                  # 待注册照片目录
│   ├── usr1.jpg             # 注册照片1
│   ├── usr2.jpg
│   └── ...
│
└── prior_data_320.bin       # 人脸检测先验框数据
```

### 6.2 特征文件格式

**文件格式**：二进制文件，无头部

| 字段 | 数据类型 | 长度 | 说明 |
|------|----------|------|------|
| 特征数据 | float32 | 128 | 128 维归一化特征向量 |

**读取方式**：

```python
with open(full_db_file, "rb") as f:
    data = f.read()
feature = np.frombuffer(data, dtype=np.float)
```

### 6.3 照片文件格式

| 字段 | 值 |
|------|-----|
| 格式 | JPEG (RGB565 编码) |
| 分辨率 | 800x480 |
| 质量 | 90% |
| 命名规则 | `usr{N}.jpg` |

---

## 七、接口设计

### 7.1 内部接口

| 接口 | 位置 | 输入 | 输出 | 说明 |
|------|------|------|------|------|
| FaceDetApp.run() | 31-103 行 | RGB888 ndarray | (boxes, landms) | 人脸检测 |
| FaceRegistrationApp.run() | 107-153 行 | RGB888 ndarray | 128维特征 | 特征提取 |
| FaceRecognition.run() | 259-319 行 | RGB888 ndarray | (boxes, recg_res) | 人脸识别 |
| FaceRegistration.run() | 408-424 行 | RGB888 ndarray, img_file | .bin 文件 | 人脸注册 |
| get_helmet_status() | 490-519 行 | 检测结果 | "helmet"/"no_helmet" | 头盔判断 |

### 7.2 外部接口（预留）

> 以下接口为服务器通信预留，需配合 `server/docs/服务器功能开发项目规划.md` 实现

| 接口 | 方向 | 数据格式 |
|------|------|----------|
| /api/register | POST | `{type, photo_name, photo, timestamp}` |
| /api/alert | POST | `{type, photo_name, status, photo, timestamp, confidence}` |
| /api/heartbeat | POST | `{type, device_id, status, timestamp}` |

---

## 八、用户交互设计

### 8.1 屏幕布局

```
┌─────────────────────────────────────────────────────────┐
│  Helmet Detection System                                │  ← 标题栏
├─────────────┬───────────────────────────────────────────┤
│             │                                           │
│   相机模式   │         检测结果显示区域                   │
│  九宫格UI   │                                           │
│             │    ┌─────────────────────────┐           │
│  左半屏      │    │                         │           │
│  (x < 400)  │    │     实时视频流           │           │
│             │    │                         │           │
│             │    └─────────────────────────┘           │
│             │                                           │
├─────────────┴───────────────────────────────────────────┤
│             │                                           │
│   右半屏     │         人脸注册提示                       │
│  (x >= 400) │     (触摸右半屏启动注册)                   │
│             │                                           │
└─────────────────────────────────────────────────────────┘
```

### 8.2 触摸操作

| 区域 | 操作 | 功能 |
|------|------|------|
| 左半屏 (x < 400) | 触摸任意位置 | 进入相机模式 |
| 右半屏 (x >= 400) | 触摸任意位置 | 进入人脸注册模式 |
| 相机模式 - 中心 | 点击 | 拍照 |
| 相机模式 - 右上/左上/左下/右下角 | 点击 | 对焦效果 |
| 相机模式 - 下方中央 | 点击 | 返回 |

### 8.3 OSD 显示元素

| 元素 | 位置 | 颜色 | 说明 |
|------|------|------|------|
| 人脸框 | 检测框位置 | 红色 (255,0,0) | thickness=4 |
| 姓名标签 | 人脸框上方 | 黄色 (255,255,0) | 32px 字体 |
| 状态标签 | 姓名下方 | 见颜色规范 | 24px 字体 |
| 九宫格线 | 全屏 | 白色 (255,255,255) | 分割左右半屏 |
| 中心十字 | 屏幕中心 | 黄色 (255,255,0) | 对焦辅助 |

---

## 九、依赖模块

### 9.1 系统依赖

```python
# K230 SDK 模块
from media.sensor import *      # 摄像头传感器
from media.display import *      # 显示输出
from media.media import *        # 媒体管理
from machine import TOUCH, LED   # 触摸、LED

# AI 推理框架
from libs.YOLO import YOLOv8
from libs.PipeLine import PipeLine
from libs.AIBase import AIBase
from libs.AI2D import Ai2d
import nncase_runtime as nn
import ulab.numpy as np
import aidemo

# 系统工具
import utime, os, ujson, gc, math
import image
```

### 9.2 外部依赖

| 依赖 | 版本 | 说明 |
|------|------|------|
| CanMV K230 SDK | - | 硬件抽象层 |
| nncase | - | 神经网络编译器/运行时 |

---

## 十、配置参数

### 10.1 可配置参数

```python
# ============ 模型配置 ============
face_det_kmodel_path = "/sdcard/examples/kmodel/face_detection_320.kmodel"
face_reg_kmodel_path = "/sdcard/examples/kmodel/face_recognition.kmodel"
helmet_kmodel_path = "/sdcard/examples/kmodel/best.kmodel"

# ============ 路径配置 ============
database_dir = "/sdcard/examples/utils/db/"        # 特征库目录
database_img_dir = "/sdcard/examples/utils/db_img/" # 照片目录

# ============ 阈值配置 ============
face_confidence_threshold = 0.5     # 人脸检测置信度
face_nms_threshold = 0.2            # 人脸检测 NMS
face_recognition_threshold = 0.75   # 人脸识别阈值
helmet_conf_threshold = 0.5         # 头盔检测置信度
helmet_nms_threshold = 0.45         # 头盔检测 NMS

# ============ 屏幕配置 ============
display_mode = "lcd"
rgb888p_size = [800, 480]           # 摄像头分辨率
```

---

## 十一、运行流程图

### 11.1 程序启动流程

```
start
  │
  ▼
初始化显示 (PipeLine)
  │
  ▼
加载模型 (人脸检测 + 人脸注册 + 头盔检测)
  │
  ▼
加载特征数据库 (db/*.bin)
  │
  ▼
显示 "Boosting Please Wait"
  │
  ▼
隐藏提示，进入主循环
```

### 11.2 主循环流程

```
while True:
  │
  ├─→ 触摸检测
  │     ├─→ 左半屏 → run_camera_mode()
  │     └─→ 右半屏 → run_registration_mode()
  │
  ├─→ 获取帧数据 img = pl.get_frame()
  │
  ├─→ 人脸识别 fr.run(img) → det_boxes, recg_res
  │
  ├─→ 头盔检测 yolo.run(img) → helmet_res
  │
  ├─→ 结果显示
  │     ├─→ 绘制人脸框
  │     ├─→ 显示姓名
  │     ├─→ 获取头盔状态
  │     ├─→ 更新时间统计
  │     └─→ 显示状态文字
  │
  └─→ gc.collect()  # 内存回收
```

---

## 十二、扩展说明

### 12.1 与服务器通信（预留）

根据 `docs/服务器功能开发项目规划.md`，后续可集成以下功能：

1. **WiFi 连接**：使用 `network.WLAN(network.STA_IF)` 连接路由器
2. **HTTP 客户端**：使用 `urequests` 库发送请求
3. **数据上报**：
   - 人脸注册完成后上传照片至服务器
   - 检测到未佩戴头盔时上报报警信息
   - 定期发送心跳包

### 12.2 后续扩展方向

| 扩展项 | 说明 |
|--------|------|
| 网络功能 | WiFi 连接、HTTP 客户端 |
| 远程管理 | 服务器端姓名映射管理 |
| 数据统计 | 报警次数统计、佩戴率报表 | 支持多台设备 |
| 多设备同时接入服务器 |

---

## 十三、附录

### 13.1 文件清单

| 文件 | 路径 | 说明 |
|------|------|------|
| combined_app.py | `d:\Programming\K230\App\combined_app.py` | 主程序入口 |
| 头文档档 | `docs/服务器功能开发项目规划.md` | 服务器功能规划 |
| API 手册 | `docs/K230_CanMV_*.mdd` | 硬件 API 文档 |

### 13.2 修订记录

| 版本 | 日期 | 修订人 | 修订内容 |
|------|------|--------|----------|
| V1.0 | 2026-02-02 | - | 初稿完成 |
