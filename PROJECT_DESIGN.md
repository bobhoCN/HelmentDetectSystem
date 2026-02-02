# 工地安全管理系统 - 项目设计规划

## 1. 项目概述

基于K230开发板的工地安全管理系统，集成LVGL图形界面，实现拍照、人脸注册、人脸识别及安全帽佩戴检测功能。

**人脸录入功能集成 `sim_cam.py` + `face_regis.py`，拍照后自动完成人脸注册。**

## 2. 系统架构

```
┌─────────────────────────────────────────────────────┐
│                  LVGL GUI 主界面                      │
│  ┌─────────┐ ┌─────────┐                           │
│  │ 监控    │ │ 人脸    │                           │
│  │ 主页    │ │ 注册    │                           │
│  └─────────┘ └─────────┘                           │
└─────────────────────────────────────────────────────┘
                          │
┌─────────────────────────────────────────────────────┐
│                   Application Layer                  │
│  ┌──────────────┐ ┌──────────────┐                 │
│  │ HelmetApp    │ │ FaceRegistrar│                 │
│  └──────────────┘ └──────────────┘                 │
└─────────────────────────────────────────────────────┘
                          │
┌─────────────────────────────────────────────────────┐
│                   AI Models                          │
│  face_detection_320.kmodel  - 人脸检测               │
│  face_recognition.kmodel    - 人脸识别               │
│  best.kmodel                - 头盔检测(YOLO)         │
└─────────────────────────────────────────────────────┘
                          │
┌─────────────────────────────────────────────────────┐
│                   K230 CanMV APIs                    │
│  Sensor | Display | Media | Touch | LED             │
└─────────────────────────────────────────────────────┘
```

## 3. 功能模块

### 3.1 人脸录入模块 (集成 sim_cam.py + face_regis.py)
- **拍照阶段**: 使用 `sim_cam.py` 界面进行拍照
  - 九宫格触摸界面
  - 彩色/黑白模式切换
  - Steady提示与1秒稳定延时
  - 拍照保存至 `/sdcard/examples/utils/db_img/`
  - LED指示灯反馈
- **注册阶段**: 使用 `face_regis.py` 自动注册
  - 从拍照保存的图片提取人脸特征
  - 自动注册到本地数据库 `/sdcard/examples/utils/db/`
  - 注册完成后返回拍照界面
- **运行方式**: 点击"人脸录入"按钮后启动

### 3.2 人脸注册模块 (`face_regis.py`)
- 从图片提取人脸特征
- 注册到本地数据库 `/sdcard/examples/utils/db/`
- 支持批量注册

### 3.3 人脸识别与头盔检测模块 (`helmet_time.py`)
- 实时人脸检测与识别
- 头盔佩戴状态检测
- 佩戴时长统计
- 状态显示（绿色/红色/黄色）

## 4. LVGL GUI设计

### 4.1 主界面结构
```
┌─────────────────────────────┐
│                            │
│       工地安全管理系统       │  ← 系统名称
│                            │
├─────────────────────────────┤
│                            │
│   ┌───────────────────┐    │
│   │   安全帽监控       │    │  ← 按钮1：启动helmet_time.py
│   └───────────────────┘    │
│                            │
│   ┌───────────────────┐    │
│   │   人脸录入         │    │  ← 按钮2：启动sim_cam.py + face_regis.py
│   └───────────────────┘    │
│                            │
│   ┌───────────────────┐    │
│   │   相机             │    │  ← 按钮3：启动sim_cam.py（独立相机）
│   └───────────────────┘    │
│                            │
└─────────────────────────────┘
```

### 4.2 按钮功能
- **安全帽监控**: 点击后启动 `helmet_time.py`，实时检测人脸和安全帽佩戴状态
- **人脸录入**: 点击后启动 `sim_cam.py` 拍照界面
  1. 用户拍照
  2. 拍照完成后自动调用 `face_regis.py` 注册人脸
  3. 注册完成后返回拍照界面继续拍照
  4. 点击"返回"退出到主界面
- **相机**: 点击后启动 `sim_cam.py`，独立拍照功能（不自动注册人脸）

### 4.3 交互说明
- **安全帽监控**: 使用 `helmet_time.py` 独立界面
- **人脸录入**: 使用 `sim_cam.py` + `face_regis.py` 集成界面
- **相机**: 使用 `sim_cam.py` 独立界面
- 子功能退出后返回主界面

## 5. 文件结构

```
D:\Programming\K230\App\
├── sim_cam.py           # 拍照功能（独立运行，已完成）
├── helmet_time.py       # 人脸识别+头盔检测（已完成）
├── face_regis.py        # 人脸注册（已完成）
├── main.py              # [待建] LVGL主入口
└── kmodel/              # 模型文件
    ├── face_detection_320.kmodel
    ├── face_recognition.kmodel
    └── best.kmodel
```

## 6. 开发计划

### Phase 1: LVGL基础框架
- [ ] 搭建LVGL Python环境
- [ ] 创建主界面框架（系统名称 + 三个按钮）
- [ ] 实现按钮点击事件处理

### Phase 2: 子功能集成
- [ ] 实现安全帽监控按钮 → 启动 `helmet_time.py`
- [ ] 实现人脸录入按钮 → 启动 `sim_cam.py` + `face_regis.py`
- [ ] 拍照后自动调用人脸注册
- [ ] 实现相机按钮 → 启动 `sim_cam.py`（独立相机）
- [ ] 子功能退出后返回主界面

### Phase 3: 优化与测试
- [ ] 按钮样式美化
- [ ] 触摸响应优化
- [ ] 整体功能测试

## 7. 关键技术参考

- **LVGL Python绑定**: https://github.com/lvgl/lv_binding_micropython/tree/update_micropython_v1.20
- **K230 CanMV API**: 已阅读 docs/ 目录下文档
- **AI模型推理**: 复用 `libs/` 目录下的 PipeLine、AIBase 等框架

## 8. 模型文件路径

| 模型 | 路径 |
|------|------|
| 人脸检测 | `/sdcard/examples/kmodel/face_detection_320.kmodel` |
| 人脸识别 | `/sdcard/examples/kmodel/face_recognition.kmodel` |
| 头盔检测 | `/sdcard/examples/kmodel/best.kmodel` |
| 人脸数据库 | `/sdcard/examples/utils/db/` |
| 注册图片 | `/sdcard/examples/utils/db_img/` |

## 9. 依赖模块

```python
# K230 CanMV 模块
from media.sensor import *
from media.display import *
from media.media import *
from machine import TOUCH, LED

# AI 推理模块
from libs.PipeLine import PipeLine
from libs.AIBase import AIBase
from libs.AI2D import Ai2d
import nncase_runtime as nn
import ulab.numpy as np

# LVGL 模块
import lvgl as lv
from lvgl import *
```

## 10. 运行方式

| 功能 | 运行方式 |
|------|----------|
| 安全帽监控 | LVGL主界面点击"安全帽监控"按钮 → 启动 `helmet_time.py` |
| 人脸录入 | LVGL主界面点击"人脸录入"按钮 → 启动 `sim_cam.py` → 拍照后自动调用 `face_regis.py` |
| 拍照(独立) | 直接执行 `sim_cam.py` |
| 批量人脸注册 | 直接执行 `face_regis.py` |
| LVGL主界面 | 执行 `main.py` |

## 11. 下一步工作

1. 确认LVGL Python绑定在K230上的兼容性
2. 创建 `main.py` 作为LVGL主界面入口
3. 实现系统名称显示
4. 实现三个功能按钮
5. 集成 `helmet_time.py` 启动功能
6. 集成 `sim_cam.py` + `face_regis.py` 人脸录入功能
7. 集成 `sim_cam.py` 独立相机功能
