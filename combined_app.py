"""
工地安全管理系统 - 融合版
起始程序: helmet_time.py
左半屏: 相机功能 (sim_cam.py)
右半屏: 人脸注册功能 (face_regis.py)
"""

from libs.YOLO import YOLOv8
import utime

from libs.PipeLine import PipeLine
from libs.AIBase import AIBase
from libs.AI2D import Ai2d
from libs.Utils import *
import os, sys, ujson, gc, math, uos
from media.media import *
from media.sensor import *
from media.display import *
from machine import TOUCH, LED
import machine
import nncase_runtime as nn
import ulab.numpy as np
import image
import aidemo
import network
import utime as time

# ============ WiFi 和服务器配置 ============
WIFI_SSID = "AIIT"
WIFI_PASSWORD = "AIIT888888"
SERVER_URL = "http://192.168.1.100:5000"
DEVICE_ID = "K230_001"


# ============ 公共类定义 (来自 helmet_time.py 和 face_regis.py) ============


# 自定义人脸检测任务类 (来自 face_regis.py)
class FaceDetApp(AIBase):
    def __init__(
        self,
        kmodel_path,
        model_input_size,
        anchors,
        confidence_threshold=0.25,
        nms_threshold=0.3,
        rgb888p_size=[1280, 720],
        display_size=[1920, 1080],
        debug_mode=0,
    ):
        super().__init__(kmodel_path, model_input_size, rgb888p_size, debug_mode)
        self.kmodel_path = kmodel_path
        self.model_input_size = model_input_size
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.anchors = anchors
        self.rgb888p_size = [ALIGN_UP(rgb888p_size[0], 16), rgb888p_size[1]]
        self.display_size = [ALIGN_UP(display_size[0], 16), display_size[1]]
        self.debug_mode = debug_mode
        self.ai2d = Ai2d(debug_mode)
        self.ai2d.set_ai2d_dtype(
            nn.ai2d_format.NCHW_FMT, nn.ai2d_format.NCHW_FMT, np.uint8, np.uint8
        )
        self.image_size = []

    def config_preprocess(self, input_image_size=None):
        with ScopedTiming("set preprocess config", self.debug_mode > 0):
            ai2d_input_size = (
                input_image_size if input_image_size else self.rgb888p_size
            )
            self.image_size = [ai2d_input_size[1], ai2d_input_size[0]]
            self.ai2d.pad(self.get_pad_param(ai2d_input_size), 0, [104, 117, 123])
            self.ai2d.resize(nn.interp_method.tf_bilinear, nn.interp_mode.half_pixel)
            self.ai2d.build(
                [1, 3, ai2d_input_size[1], ai2d_input_size[0]],
                [1, 3, self.model_input_size[1], self.model_input_size[0]],
            )

    def postprocess(self, results):
        with ScopedTiming("postprocess", self.debug_mode > 0):
            res = aidemo.face_det_post_process(
                self.confidence_threshold,
                self.nms_threshold,
                self.model_input_size[0],
                self.anchors,
                self.image_size,
                results,
            )
            if len(res) == 0:
                return res, res
            else:
                return res[0], res[1]

    def get_pad_param(self, image_input_size):
        dst_w = self.model_input_size[0]
        dst_h = self.model_input_size[1]
        ratio_w = dst_w / image_input_size[0]
        ratio_h = dst_h / image_input_size[1]
        if ratio_w < ratio_h:
            ratio = ratio_w
        else:
            ratio = ratio_h
        new_w = (int)(ratio * image_input_size[0])
        new_h = (int)(ratio * image_input_size[1])
        dw = (dst_w - new_w) / 2
        dh = (dst_h - new_h) / 2
        top = (int)(round(0))
        bottom = (int)(round(dh * 2 + 0.1))
        left = (int)(round(0))
        right = (int)(round(dw * 2 - 0.1))
        return [0, 0, 0, 0, top, bottom, left, right]


# 自定义人脸注册任务类
class FaceRegistrationApp(AIBase):
    def __init__(
        self,
        kmodel_path,
        model_input_size,
        rgb888p_size=[1920, 1080],
        display_size=[1920, 1080],
        debug_mode=0,
    ):
        super().__init__(kmodel_path, model_input_size, rgb888p_size, debug_mode)
        self.kmodel_path = kmodel_path
        self.model_input_size = model_input_size
        self.rgb888p_size = [ALIGN_UP(rgb888p_size[0], 16), rgb888p_size[1]]
        self.display_size = [ALIGN_UP(display_size[0], 16), display_size[1]]
        self.debug_mode = debug_mode
        self.umeyama_args_112 = [
            38.2946,
            51.6963,
            73.5318,
            51.5014,
            56.0252,
            71.7366,
            41.5493,
            92.3655,
            70.7299,
            92.2041,
        ]
        self.ai2d = Ai2d(debug_mode)
        self.ai2d.set_ai2d_dtype(
            nn.ai2d_format.NCHW_FMT, nn.ai2d_format.NCHW_FMT, np.uint8, np.uint8
        )

    def config_preprocess(self, landm, input_image_size=None):
        with ScopedTiming("set preprocess config", self.debug_mode > 0):
            ai2d_input_size = (
                input_image_size if input_image_size else self.rgb888p_size
            )
            affine_matrix = self.get_affine_matrix(landm)
            self.ai2d.affine(nn.interp_method.cv2_bilinear, 0, 0, 127, 1, affine_matrix)
            self.ai2d.build(
                [1, 3, ai2d_input_size[1], ai2d_input_size[0]],
                [1, 3, self.model_input_size[1], self.model_input_size[0]],
            )

    def postprocess(self, results):
        with ScopedTiming("postprocess", self.debug_mode > 0):
            return results[0][0]

    def svd22(self, a):
        s = [0.0, 0.0]
        u = [0.0, 0.0, 0.0, 0.0]
        v = [0.0, 0.0, 0.0, 0.0]
        s[0] = (
            math.sqrt((a[0] - a[3]) ** 2 + (a[1] + a[2]) ** 2)
            + math.sqrt((a[0] + a[3]) ** 2 + (a[1] - a[2]) ** 2)
        ) / 2
        s[1] = abs(s[0] - math.sqrt((a[0] - a[3]) ** 2 + (a[1] + a[2]) ** 2))
        v[2] = (
            math.sin(
                (
                    math.atan2(
                        2 * (a[0] * a[1] + a[2] * a[3]),
                        a[0] ** 2 - a[1] ** 2 + a[2] ** 2 - a[3] ** 2,
                    )
                )
                / 2
            )
            if s[0] > s[1]
            else 0
        )
        v[0] = math.sqrt(1 - v[2] ** 2)
        v[1] = -v[2]
        v[3] = v[0]
        u[0] = -(a[0] * v[0] + a[1] * v[2]) / s[0] if s[0] != 0 else 1
        u[2] = -(a[2] * v[0] + a[3] * v[2]) / s[0] if s[0] != 0 else 0
        u[1] = (a[0] * v[1] + a[1] * v[3]) / s[1] if s[1] != 0 else -u[2]
        u[3] = (a[2] * v[1] + a[3] * v[3]) / s[1] if s[1] != 0 else u[0]
        v[0] = -v[0]
        v[2] = -v[2]
        return u, s, v

    def image_umeyama_112(self, src):
        SRC_NUM = 5
        SRC_DIM = 2
        src_mean = [0.0, 0.0]
        dst_mean = [0.0, 0.0]
        for i in range(0, SRC_NUM * 2, 2):
            src_mean[0] += src[i]
            src_mean[1] += src[i + 1]
            dst_mean[0] += self.umeyama_args_112[i]
            dst_mean[1] += self.umeyama_args_112[i + 1]
        src_mean[0] /= SRC_NUM
        src_mean[1] /= SRC_NUM
        dst_mean[0] /= SRC_NUM
        dst_mean[1] /= SRC_NUM
        src_demean = [[0.0, 0.0] for _ in range(SRC_NUM)]
        dst_demean = [[0.0, 0.0] for _ in range(SRC_NUM)]
        for i in range(SRC_NUM):
            src_demean[i][0] = src[2 * i] - src_mean[0]
            src_demean[i][1] = src[2 * i + 1] - src_mean[1]
            dst_demean[i][0] = self.umeyama_args_112[2 * i] - dst_mean[0]
            dst_demean[i][1] = self.umeyama_args_112[2 * i + 1] - dst_mean[1]
        A = [[0.0, 0.0], [0.0, 0.0]]
        for i in range(SRC_DIM):
            for k in range(SRC_DIM):
                for j in range(SRC_NUM):
                    A[i][k] += dst_demean[j][i] * src_demean[j][k]
                A[i][k] /= SRC_NUM
        T = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        U, S, V = self.svd22([A[0][0], A[0][1], A[1][0], A[1][1]])
        T[0][0] = U[0] * V[0] + U[1] * V[2]
        T[0][1] = U[0] * V[1] + U[1] * V[3]
        T[1][0] = U[2] * V[0] + U[3] * V[2]
        T[1][1] = U[2] * V[1] + U[3] * V[3]
        scale = 1.0
        src_demean_mean = [0.0, 0.0]
        src_demean_var = [0.0, 0.0]
        for i in range(SRC_NUM):
            src_demean_mean[0] += src_demean[i][0]
            src_demean_mean[1] += src_demean[i][1]
        src_demean_mean[0] /= SRC_NUM
        src_demean_mean[1] /= SRC_NUM
        for i in range(SRC_NUM):
            src_demean_var[0] += (src_demean_mean[0] - src_demean[i][0]) ** 2
            src_demean_var[1] += (src_demean_mean[1] - src_demean[i][1]) ** 2
        src_demean_var[0] /= SRC_NUM
        src_demean_var[1] /= SRC_NUM
        scale = 1.0 / (src_demean_var[0] + src_demean_var[1]) * (S[0] + S[1])
        T[0][2] = dst_mean[0] - scale * (T[0][0] * src_mean[0] + T[0][1] * src_mean[1])
        T[1][2] = dst_mean[1] - scale * (T[1][0] * src_mean[0] + T[1][1] * src_mean[1])
        T[0][0] *= scale
        T[0][1] *= scale
        T[1][0] *= scale
        T[1][1] *= scale
        return T

    def get_affine_matrix(self, sparse_points):
        with ScopedTiming("get_affine_matrix", self.debug_mode > 1):
            matrix_dst = self.image_umeyama_112(sparse_points)
            return [
                matrix_dst[0][0],
                matrix_dst[0][1],
                matrix_dst[0][2],
                matrix_dst[1][0],
                matrix_dst[1][1],
                matrix_dst[1][2],
            ]


# ============ 人脸识别类 (来自 helmet_time.py) ============


class FaceRecognition:
    def __init__(
        self,
        face_det_kmodel,
        face_reg_kmodel,
        det_input_size,
        reg_input_size,
        database_dir,
        anchors,
        confidence_threshold=0.25,
        nms_threshold=0.3,
        face_recognition_threshold=0.75,
        rgb888p_size=[1280, 720],
        display_size=[1920, 1080],
        debug_mode=0,
    ):
        self.face_det_kmodel = face_det_kmodel
        self.face_reg_kmodel = face_reg_kmodel
        self.det_input_size = det_input_size
        self.reg_input_size = reg_input_size
        self.database_dir = database_dir
        self.anchors = anchors
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.face_recognition_threshold = face_recognition_threshold
        self.rgb888p_size = [ALIGN_UP(rgb888p_size[0], 16), rgb888p_size[1]]
        self.display_size = [ALIGN_UP(display_size[0], 16), display_size[1]]
        self.debug_mode = debug_mode
        self.max_register_face = 100
        self.feature_num = 128
        self.valid_register_face = 0
        self.db_name = []
        self.db_data = []
        self.face_det = FaceDetApp(
            self.face_det_kmodel,
            model_input_size=self.det_input_size,
            anchors=self.anchors,
            confidence_threshold=self.confidence_threshold,
            nms_threshold=self.nms_threshold,
            rgb888p_size=self.rgb888p_size,
            display_size=self.display_size,
            debug_mode=0,
        )
        self.face_reg = FaceRegistrationApp(
            self.face_reg_kmodel,
            model_input_size=self.reg_input_size,
            rgb888p_size=self.rgb888p_size,
            display_size=self.display_size,
        )
        self.face_det.config_preprocess()
        self.database_init()

    def run(self, input_np):
        det_boxes, landms = self.face_det.run(input_np)
        recg_res = []
        for landm in landms:
            self.face_reg.config_preprocess(landm)
            feature = self.face_reg.run(input_np)
            res = self.database_search(feature)
            recg_res.append(res)
        return det_boxes, recg_res

    def database_init(self):
        with ScopedTiming("database_init", self.debug_mode > 1):
            db_file_list = os.listdir(self.database_dir)
            for db_file in db_file_list:
                if not db_file.endswith(".bin"):
                    continue
                if self.valid_register_face >= self.max_register_face:
                    break
                full_db_file = self.database_dir + db_file
                with open(full_db_file, "rb") as f:
                    data = f.read()
                feature = np.frombuffer(data, dtype=np.float)
                self.db_data.append(feature)
                name = db_file.split(".")[0]
                self.db_name.append(name)
                self.valid_register_face += 1

    def database_reset(self):
        with ScopedTiming("database_reset", self.debug_mode > 1):
            self.db_name = []
            self.db_data = []
            self.valid_register_face = 0

    def database_search(self, feature):
        with ScopedTiming("database_search", self.debug_mode > 1):
            v_id = -1
            v_score_max = 0.0
            feature /= np.linalg.norm(feature)
            for i in range(self.valid_register_face):
                db_feature = self.db_data[i]
                db_feature /= np.linalg.norm(db_feature)
                v_score = np.dot(feature, db_feature) / 2 + 0.5
                if v_score > v_score_max:
                    v_score_max = v_score
                    v_id = i
            if v_id == -1:
                return "unknown"
            elif v_score_max < self.face_recognition_threshold:
                return "unknown"
            else:
                result = "name: {}, score:{}".format(self.db_name[v_id], v_score_max)
                return result


# ============ 人脸注册类 (来自 face_regis.py) ============


class FaceRegistration:
    def __init__(
        self,
        face_det_kmodel,
        face_reg_kmodel,
        det_input_size,
        reg_input_size,
        database_dir,
        anchors,
        confidence_threshold=0.25,
        nms_threshold=0.3,
        rgb888p_size=[1280, 720],
        display_size=[1920, 1080],
        debug_mode=0,
    ):
        self.face_det_kmodel = face_det_kmodel
        self.face_reg_kmodel = face_reg_kmodel
        self.det_input_size = det_input_size
        self.reg_input_size = reg_input_size
        self.database_dir = database_dir
        self.anchors = anchors
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.rgb888p_size = [ALIGN_UP(rgb888p_size[0], 16), rgb888p_size[1]]
        self.display_size = [ALIGN_UP(display_size[0], 16), display_size[1]]
        self.debug_mode = debug_mode
        self.face_det = FaceDetApp(
            self.face_det_kmodel,
            model_input_size=self.det_input_size,
            anchors=self.anchors,
            confidence_threshold=self.confidence_threshold,
            nms_threshold=self.nms_threshold,
            debug_mode=0,
        )
        self.face_reg = FaceRegistrationApp(
            self.face_reg_kmodel,
            model_input_size=self.reg_input_size,
            rgb888p_size=self.rgb888p_size,
        )

    def run(self, input_np, img_file):
        self.face_det.config_preprocess(
            input_image_size=[input_np.shape[3], input_np.shape[2]]
        )
        det_boxes, landms = self.face_det.run(input_np)
        if det_boxes:
            if det_boxes.shape[0] == 1:
                db_i_name = img_file.split(".")[0]
                self.face_reg.config_preprocess(
                    landms[0], input_image_size=[input_np.shape[3], input_np.shape[2]]
                )
                for landm in landms:
                    reg_result = self.face_reg.run(input_np)
                    with open(
                        self.database_dir + "{}.bin".format(db_i_name), "wb"
                    ) as file:
                        file.write(reg_result.tobytes())

    def image2rgb888array(self, img):
        with ScopedTiming("fr_kpu_deinit", self.debug_mode > 0):
            img_data_rgb888 = img.to_rgb888()
            img_hwc = img_data_rgb888.to_numpy_ref()
            shape = img_hwc.shape
            img_tmp = img_hwc.reshape((shape[0] * shape[1], shape[2]))
            img_tmp_trans = img_tmp.transpose()
            img_res = img_tmp_trans.copy()
            return img_res.reshape((1, shape[2], shape[0], shape[1]))


# ============ 工具函数 (来自 helmet_time.py) ============


def parse_name_from_recg(recg_text):
    if not recg_text or recg_text == "unknown":
        return None
    if recg_text.startswith("name:"):
        parts = recg_text.split(",")
        if len(parts) > 0 and ":" in parts[0]:
            return parts[0].split(":", 1)[1].strip()
    return None


def scale_rect(rect, src_size, dst_size):
    x, y, w, h = rect
    sx = float(dst_size[0]) / float(src_size[0])
    sy = float(dst_size[1]) / float(src_size[1])
    x = int(round(x * sx))
    y = int(round(y * sy))
    w = int(round(w * sx))
    h = int(round(h * sy))
    return [x, y, w, h]


def expand_face_box(
    face_box, display_size, up_ratio=0.6, down_ratio=0.2, side_ratio=0.2
):
    x, y, w, h = face_box
    ex = int(w * side_ratio)
    ey_up = int(h * up_ratio)
    ey_down = int(h * down_ratio)
    nx = x - ex
    ny = y - ey_up
    nw = w + ex * 2
    nh = h + ey_up + ey_down
    if nx < 0:
        nw += nx
        nx = 0
    if ny < 0:
        nh += ny
        ny = 0
    if nx + nw > display_size[0]:
        nw = display_size[0] - nx
    if ny + nh > display_size[1]:
        nh = display_size[1] - ny
    return [nx, ny, nw, nh]


def point_in_box(px, py, box):
    x, y, w, h = box
    return (px >= x) and (px <= x + w) and (py >= y) and (py <= y + h)


def get_helmet_status(
    face_box_disp, helmet_res, labels, helmet_label, no_helmet_label, display_size
):
    if not helmet_res:
        return "unknown"
    dets, ids, scores = helmet_res
    if not dets:
        return "unknown"
    helmet_id = labels.index(helmet_label) if helmet_label in labels else -1
    no_helmet_id = labels.index(no_helmet_label) if no_helmet_label in labels else -1
    head_box = expand_face_box(face_box_disp, display_size)
    found_helmet = False
    found_no_helmet = False
    for i in range(len(dets)):
        cls_id = int(ids[i])
        if cls_id != helmet_id and cls_id != no_helmet_id:
            continue
        x, y, w, h = dets[i]
        cx = x + w // 2
        cy = y + h // 2
        if point_in_box(cx, cy, head_box):
            if cls_id == helmet_id:
                found_helmet = True
            elif cls_id == no_helmet_id:
                found_no_helmet = True
    if found_helmet:
        return "helmet"
    if found_no_helmet:
        return "no_helmet"
    return "unknown"


# ============ 时间跟踪类 (来自 helmet_time.py) ============


class HelmetTimeTracker:
    def __init__(self):
        self.state = {}

    def _get_state(self, name):
        if name not in self.state:
            self.state[name] = {
                "helmet_ms": 0,
                "no_helmet_ms": 0,
                "last_ts": None,
                "last_status": "unknown",
            }
        return self.state[name]

    def update(self, name, status, now_ms):
        st = self._get_state(name)
        if st["last_ts"] is None:
            st["last_ts"] = now_ms
            st["last_status"] = status
            return
        dt = utime.ticks_diff(now_ms, st["last_ts"])
        if st["last_status"] == "helmet":
            st["helmet_ms"] += dt
        elif st["last_status"] == "no_helmet":
            st["no_helmet_ms"] += dt
        st["last_ts"] = now_ms
        st["last_status"] = status

    def mark_absent(self, present_names):
        for name in self.state:
            if name not in present_names:
                self.state[name]["last_ts"] = None
                self.state[name]["last_status"] = "unknown"

    def format_status(self, name, status):
        st = self._get_state(name)
        helmet_sec = st["helmet_ms"] / 1000.0
        no_helmet_sec = st["no_helmet_ms"] / 1000.0
        return "status:{} on:{:.1f}s off:{:.1f}s".format(
            status, helmet_sec, no_helmet_sec
        )


# ============ WiFi 管理类 ============


class WiFiManager:
    """WiFi 连接管理类"""

    def __init__(self, ssid, password):
        self.ssid = ssid
        self.password = password
        self.sta = network.WLAN(network.STA_IF)
        self.connected = False

    def connect(self):
        """连接 WiFi 网络"""
        print("[WiFiManager] 正在连接 WiFi: {}".format(self.ssid))
        self.sta.active(True)
        self.sta.connect(self.ssid, self.password)

        # 等待连接
        retry_count = 0
        max_retries = 30  # 最多等待 30 秒
        while not self.sta.isconnected() and retry_count < max_retries:
            time.sleep_ms(1000)
            retry_count += 1
            print("[WiFiManager] 等待连接... {}s".format(retry_count))

        if self.sta.isconnected():
            self.connected = True
            ip = self.sta.ifconfig()[0]
            print("[WiFiManager] WiFi 连接成功, IP: {}".format(ip))
            return True
        else:
            print("[WiFiManager] WiFi 连接失败")
            return False

    def is_connected(self):
        """检查连接状态"""
        return self.sta.isconnected() and self.connected

    def get_ip(self):
        """获取 IP 地址"""
        if self.is_connected():
            return self.sta.ifconfig()[0]
        return None

    def disconnect(self):
        """断开 WiFi 连接"""
        self.sta.active(False)
        self.connected = False
        print("[WiFiManager] WiFi 已断开")


# ============ HTTP 客户端类 ============


class HTTPClient:
    """HTTP 客户端类，负责与服务器通信（请求直接 print 打印）"""

    def __init__(self, server_url, device_id):
        self.server_url = server_url
        self.device_id = device_id

    def _get_timestamp(self):
        """获取当前时间戳"""
        import ujson
        # 简化的时间戳格式
        now = time.localtime()
        return "{:04d}-{:02d}-{:02d} {:02d}:{:02d}:{:02d}".format(
            now[0], now[1], now[2], now[3], now[4], now[5]
        )

    def _print_request(self, endpoint, data_type, data):
        """打印请求信息"""
        print("=" * 50)
        print("[HTTPClient] 发送 {} 请求".format(data_type))
        print("[HTTPClient] URL: {}{}".format(self.server_url, endpoint))
        print("[HTTPClient] 时间: {}".format(self._get_timestamp()))
        print("[HTTPClient] 设备ID: {}".format(self.device_id))
        print("[HTTPClient] 数据:")
        for key, value in data.items():
            if key == "photo":
                print("  - {}: <base64 photo data, len={}>".format(key, len(value)))
            else:
                print("  - {}: {}".format(key, value))
        print("=" * 50)

    def register(self, photo_name, photo_data):
        """人脸注册上报"""
        data = {
            "type": "register",
            "photo_name": photo_name,
            "photo": photo_data,  # Base64 编码
            "timestamp": self._get_timestamp()
        }
        self._print_request("/api/register", "人脸注册", data)
        # 实际发送时启用以下代码:
        # import urequests
        # response = urequests.post(self.server_url + "/api/register", json=data)
        # return response.json()
        return {"status": "pending", "message": "请求已记录(模拟)", "photo_name": photo_name}

    def send_alert(self, photo_name, status, photo_data, confidence):
        """头盔检测报警上报"""
        data = {
            "type": "alert",
            "photo_name": photo_name,
            "status": status,
            "photo": photo_data,
            "timestamp": self._get_timestamp(),
            "confidence": confidence
        }
        self._print_request("/api/alert", "头盔报警", data)
        # 实际发送时启用以下代码:
        # import urequests
        # response = urequests.post(self.server_url + "/api/alert", json=data)
        # return response.json()
        return {"status": "success", "message": "报警已接收(模拟)", "alert_id": "ALT_SIM_001", "user_name": "待查询"}

    def heartbeat(self):
        """心跳检测"""
        data = {
            "type": "heartbeat",
            "device_id": self.device_id,
            "status": "online",
            "timestamp": self._get_timestamp()
        }
        self._print_request("/api/heartbeat", "心跳", data)
        # 实际发送时启用以下代码:
        # import urequests
        # response = urequests.post(self.server_url + "/api/heartbeat", json=data)
        # return response.json()
        return {"status": "success", "message": "心跳已记录(模拟)"}


# ============ 相机功能 (来自 sim_cam.py) ============

# 屏幕分辨率
SCREEN_WIDTH = 800
SCREEN_HEIGHT = 480

# 九宫格分割线
X_LINES = [266, 532]
Y_LINES = [160, 320]

# 图片保存目录
IMAGE_DIR = "/sdcard/examples/utils/db_img"

# 拍照模式
is_color_mode = True

# 拍照指示灯
photo_led = LED("LED_BLUE")

# 用户编号计数器
user_counter = 0


def get_max_user_number():
    """获取已有的最大用户编号"""
    try:
        max_num = 0
        files = os.listdir(IMAGE_DIR)
        for f in files:
            if f.startswith("usr") and f.endswith(".jpg"):
                try:
                    num = int(f[3:-4])  # 提取数字部分
                    if num > max_num:
                        max_num = num
                except:
                    pass
        return max_num
    except:
        return 0


def get_grid_position(x, y):
    """根据触摸点坐标获取九宫格位置"""
    col = 0
    row = 0
    if x >= X_LINES[0] and x < X_LINES[1]:
        col = 1
    elif x >= X_LINES[1]:
        col = 2
    if y >= Y_LINES[0] and y < Y_LINES[1]:
        row = 1
    elif y >= Y_LINES[1]:
        row = 2
    return (col, row)


def is_corner(col, row):
    """判断是否为四角区域"""
    return (
        (col == 0 and row == 0)
        or (col == 2 and row == 0)
        or (col == 0 and row == 2)
        or (col == 2 and row == 2)
    )


def is_top_center(col, row):
    """判断是否为上方中央区域"""
    return col == 1 and row == 0


def is_center(col, row):
    """判断是否为中心区域"""
    return col == 1 and row == 1


def is_bottom_center(col, row):
    """判断是否为下方中央区域"""
    return col == 1 and row == 2


def go_back():
    """返回上一层的处理函数"""
    return True


def draw_focus_effect(osd_img):
    """绘制对焦效果"""
    osd_img.draw_rectangle((373, 213, 53, 53), (255, 255, 0), thickness=3)
    osd_img.draw_rectangle(
        (338, 170, 125, 35), (0, 0, 0), alpha=150, fill=True, corner_radius=8
    )
    osd_img.draw_string_advanced(352, 170, 32, "FOCUS", (255, 255, 0))


def take_photo(pl, color_mode):
    """拍照并保存 - 显示Steady同时展示实时画面，等待1秒再拍摄"""
    global user_counter
    try:
        photo_led.on()
        steady_start = utime.ticks_ms()

        # 等待1秒，同时显示实时画面和Steady提示
        while utime.ticks_diff(utime.ticks_ms(), steady_start) < 1000:
            os.exitpoint()

            # 获取实时画面
            steady_img = pl.get_frame()
            if steady_img is None:
                continue

            # 在 OSD 上显示 Steady 提示
            pl.osd_img.clear()
            pl.osd_img.draw_rectangle(
                (320, 170, 160, 35), (0, 0, 0), alpha=150, fill=True, corner_radius=8
            )
            pl.osd_img.draw_string_advanced(345, 170, 32, "Steady...", (255, 255, 0))
            pl.show_image()

        # 实际拍照
        try:
            os.listdir(IMAGE_DIR)
        except:
            os.mkdir(IMAGE_DIR)

        # 获取帧数据 - pl.get_frame() 返回 ndarray
        frame_data = pl.get_frame()
        if frame_data is None:
            photo_led.off()
            return False

        # 转换为标准 HWC 格式 (480, 800, 3)
        if len(frame_data.shape) == 2:
            # 已经是 2D (H, W)，需要扩展为 3 通道
            h, w = frame_data.shape[0], frame_data.shape[1]
            frame_hwc = np.zeros((h, w, 3), dtype=np.uint8)
            frame_hwc[:, :, 0] = frame_data
            frame_hwc[:, :, 1] = frame_data
            frame_hwc[:, :, 2] = frame_data
            frame_data = frame_hwc
        elif frame_data.shape[0] == 3:
            # CHW 格式 (3, 480, 800) -> (480, 800, 3)
            c, h, w = frame_data.shape[0], frame_data.shape[1], frame_data.shape[2]
            frame_hwc = np.zeros((h, w, 3), dtype=np.uint8)
            frame_hwc[:, :, 0] = frame_data[0, :, :]
            frame_hwc[:, :, 1] = frame_data[1, :, :]
            frame_hwc[:, :, 2] = frame_data[2, :, :]
            frame_data = frame_hwc
        elif len(frame_data.shape) == 3 and frame_data.shape[2] != 3:
            if frame_data.shape[2] == 1:
                frame_data = np.concatenate([frame_data] * 3, axis=2)
            h, w = frame_data.shape[0], frame_data.shape[1]
        else:
            h, w = frame_data.shape[0], frame_data.shape[1]

        # 检测已有照片，获取最大编号
        max_num = get_max_user_number()
        user_counter = max_num + 1

        # 保存为 JPG 格式
        filename = "{}/usr{}.jpg".format(IMAGE_DIR, user_counter)
        frame_rgb = frame_data.copy()

        img_save = image.Image(
            w, h, image.RGB888, alloc=image.ALLOC_REF, data=frame_rgb
        )

        # 转换为 RGB565 并保存
        img_save = img_save.to_rgb565()
        img_save.compress_for_ide()
        img_save.save(filename, quality=90)

        photo_led.off()

        # 拍照完成显示 Capture Photo
        pl.osd_img.clear()
        pl.osd_img.draw_rectangle(
            (265, 170, 270, 35), (0, 0, 0), alpha=150, fill=True, corner_radius=8
        )
        pl.osd_img.draw_string_advanced(295, 170, 32, "Capture Photo", (255, 255, 0))
        pl.osd_img.draw_rectangle((373, 213, 53, 53), (255, 255, 0), thickness=3)
        pl.show_image()
        utime.sleep_ms(500)
        return True
    except Exception as e:
        photo_led.off()
        import sys

        sys.print_exception(e)
        return False


def run_camera_mode(pl):
    """运行相机模式 (左半屏调用) - 使用 PipeLine 的帧和 OSD"""
    global is_color_mode
    tp = TOUCH(0)

    # 九宫格区域
    X_LINES = [266, 532]
    Y_LINES = [160, 320]

    focus_active = False
    focus_timer = 0
    camera_running = True

    while camera_running:
        os.exitpoint()

        # 使用 PipeLine 获取帧用于检测
        frame_data = pl.get_frame()
        if frame_data is None:
            continue

        # 清除 OSD 层
        pl.osd_img.clear()

        # 触摸检测
        points = tp.read()
        for point in points:
            if point.event == TOUCH.EVENT_DOWN:
                col, row = get_grid_position(point.x, point.y)

                if is_corner(col, row):
                    focus_active = True
                    focus_timer = 50
                elif is_bottom_center(col, row):
                    if go_back():
                        camera_running = False
                else:
                    take_photo(pl, is_color_mode)

        # 绘制对焦效果
        if focus_active and focus_timer > 0:
            draw_focus_effect(pl.osd_img)
            focus_timer -= 1
        else:
            focus_active = False

        # 九宫格线
        pl.osd_img.draw_line(
            (0, Y_LINES[0], SCREEN_WIDTH, Y_LINES[0]), (255, 255, 255), thickness=1
        )
        pl.osd_img.draw_line(
            (0, Y_LINES[1], SCREEN_WIDTH, Y_LINES[1]), (255, 255, 255), thickness=1
        )
        pl.osd_img.draw_line(
            (X_LINES[0], 0, X_LINES[0], SCREEN_HEIGHT), (255, 255, 255), thickness=1
        )
        pl.osd_img.draw_line(
            (X_LINES[1], 0, X_LINES[1], SCREEN_HEIGHT), (255, 255, 255), thickness=1
        )

        # 绘制中心十字标记
        pl.osd_img.draw_cross(
            (SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2), (255, 255, 0), size=8, thickness=2
        )

        # 绘制模式指示器
        pl.osd_img.draw_rectangle(
            (280, 55, 240, 35), (0, 0, 0), alpha=80, fill=True, corner_radius=10
        )
        pl.osd_img.draw_string_advanced(295, 58, 28, "Take Photo", (255, 255, 255))

        # 绘制应用名称
        pl.osd_img.draw_rectangle(
            (280, 365, 240, 55), (0, 0, 0), alpha=80, fill=True, corner_radius=10
        )
        pl.osd_img.draw_string_advanced(312, 365, 28, "Light Camera", (255, 255, 255))
        pl.osd_img.draw_string_advanced(352, 393, 28, "Back", (255, 255, 255))

        # 显示到屏幕
        pl.show_image()


def run_registration_mode(
    pl,
    fr_main,
    yolo_main,
    face_det_kmodel_path,
    face_reg_kmodel_path,
    anchors,
    face_det_input_size,
    face_reg_input_size,
    rgb888p_size,
    display_size,
    database_dir,
    database_img_dir,
    http_client=None,
):
    """运行人脸注册模式 (右半屏调用)"""

    # 显示 Boosting Face Register
    pl.osd_img.clear()
    pl.osd_img.draw_rectangle(
        (180, 170, 440, 110), (0, 0, 0), alpha=150, fill=True, corner_radius=15
    )
    pl.osd_img.draw_string_advanced(250, 170, 48, "Boosting Face", (255, 255, 0))
    pl.osd_img.draw_string_advanced(250, 220, 48, "Register", (255, 255, 0))
    pl.show_image()
    utime.sleep_ms(100)

    confidence_threshold = 0.8
    nms_threshold = 0.2

    # 初始化人脸注册
    fr = FaceRegistration(
        face_det_kmodel_path,
        face_reg_kmodel_path,
        det_input_size=face_det_input_size,
        reg_input_size=face_reg_input_size,
        database_dir=database_dir,
        anchors=anchors,
        confidence_threshold=confidence_threshold,
        nms_threshold=nms_threshold,
        rgb888p_size=rgb888p_size,
        display_size=display_size,
    )

    # 隐藏 Boosting 提示
    pl.osd_img.clear()
    pl.show_image()

    # 获取图像列表并注册
    try:
        img_list = os.listdir(database_img_dir)
    except:
        img_list = []

    # 过滤 jpg 文件
    img_files = [f for f in img_list if f.endswith(".jpg")]
    total_count = len(img_files)
    current_count = 0

    for img_file in img_files:
        current_count += 1
        # 显示进度
        pl.osd_img.clear()
        pl.osd_img.draw_rectangle(
            (200, 200, 400, 80), (0, 0, 0), alpha=150, fill=True, corner_radius=15
        )
        pl.osd_img.draw_string_advanced(
            260,
            205,
            32,
            "Progress: {}/{}".format(current_count, total_count),
            (255, 255, 0),
        )
        pl.show_image()

        full_img_file = database_img_dir + img_file
        img = image.Image(full_img_file)
        img.compress_for_ide()
        rgb888p_img_ndarry = fr.image2rgb888array(img)
        fr.run(rgb888p_img_ndarry, img_file)

        # ============ 人脸注册上报 ============
        if http_client:
            photo_name = img_file.split(".")[0]  # 如 "usr1"
            photo_data = "base64_placeholder"  # 实际应读取照片文件并编码
            print("\n[Register] 人脸注册完成，正在上报服务器...")
            print("[Register] 照片编号: {}".format(photo_name))
            result = http_client.register(photo_name=photo_name, photo_data=photo_data)
            print("[Register] 服务器响应: {}".format(result))

        gc.collect()

    fr.face_det.deinit()
    fr.face_reg.deinit()
    gc.collect()

    # 注册完成显示 Register Completed
    pl.osd_img.clear()
    pl.osd_img.draw_rectangle(
        (200, 200, 400, 80), (0, 0, 0), alpha=150, fill=True, corner_radius=15
    )
    pl.osd_img.draw_string_advanced(270, 205, 32, "Register Completed", (255, 255, 0))
    pl.show_image()
    utime.sleep_ms(1500)

    # 注册完成显示提示并重启
    pl.osd_img.clear()
    pl.osd_img.draw_rectangle(
        (150, 180, 500, 100), (0, 0, 0), alpha=150, fill=True, corner_radius=15
    )
    pl.osd_img.draw_string_advanced(220, 185, 40, "Rebooting...", (255, 255, 0))
    pl.osd_img.draw_string_advanced(220, 230, 40, "Please Wait", (255, 255, 0))
    pl.show_image()
    utime.sleep_ms(2000)

    # 清理资源
    try:
        fr_main.face_det.deinit()
        fr_main.face_reg.deinit()
        yolo_main.deinit()
        pl.destroy()
        Display.deinit()
        MediaManager.deinit()
    except:
        pass

    # 重启程序
    os.exitpoint(os.EXITPOINT_ENABLE_SLEEP)
    utime.sleep_ms(100)
    machine.reset()


# ============ 主程序 ============

if __name__ == "__main__":
    # 显示设置 - LCD屏幕
    display_mode = "lcd"
    rgb888p_size = [800, 480]

    # 人脸识别模型
    face_det_kmodel_path = "/sdcard/examples/kmodel/face_detection_320.kmodel"
    face_reg_kmodel_path = "/sdcard/examples/kmodel/face_recognition.kmodel"
    anchors_path = "/sdcard/examples/utils/prior_data_320.bin"
    database_dir = "/sdcard/examples/utils/db/"
    database_img_dir = "/sdcard/examples/utils/db_img/"
    face_det_input_size = [320, 320]
    face_reg_input_size = [112, 112]
    face_confidence_threshold = 0.5
    face_nms_threshold = 0.2
    face_recognition_threshold = 0.75

    # 头盔检测模型
    helmet_kmodel_path = "/sdcard/examples/kmodel/best.kmodel"
    helmet_labels = ["helmet", "no_helmet"]
    helmet_input_size = [320, 320]
    helmet_conf_threshold = 0.5
    helmet_nms_threshold = 0.45

    target_names = []
    show_unknown = False

    anchors = np.fromfile(anchors_path, dtype=np.float)
    anchors = anchors.reshape((4200, 4))

    pl = PipeLine(rgb888p_size=rgb888p_size, display_mode=display_mode)
    pl.create(vflip=True, hmirror=True)
    display_size = pl.get_display_size()

    # 显示 Boosting Please Wait
    pl.osd_img.clear()
    pl.osd_img.draw_rectangle(
        (200, 170, 400, 110), (0, 0, 0), alpha=150, fill=True, corner_radius=15
    )
    pl.osd_img.draw_string_advanced(280, 170, 48, "Boosting", (255, 255, 0))
    pl.osd_img.draw_string_advanced(280, 220, 48, "Please Wait", (255, 255, 0))
    pl.show_image()
    utime.sleep_ms(100)

        # ============ 初始化网络模块 ============
    print("\n" + "=" * 60)
    print("[Main] 正在初始化网络模块...")
    print("[Main] WiFi SSID: {}".format(WIFI_SSID))
    print("[Main] 服务器地址: {}".format(SERVER_URL))
    print("[Main] 设备ID: {}".format(DEVICE_ID))
    print("=" * 60)
    wifi_manager = WiFiManager(WIFI_SSID, WIFI_PASSWORD)
    wifi_connected = wifi_manager.connect()

    if wifi_connected:
        http_client = HTTPClient(SERVER_URL, DEVICE_ID)
        ip = wifi_manager.get_ip()
        print("\n" + "=" * 60)
        print("[Main] 网络初始化成功!")
        print("[Main] IP地址: {}".format(ip))
        print("[Main] HTTP客户端已就绪")
        print("=" * 60 + "\n")
    else:
        http_client = None
        print("\n" + "=" * 60)
        print("[Main] WiFi 连接失败，网络功能不可用")
        print("[Main] 将以离线模式运行")
        print("=" * 60 + "\n")

    # 初始化人脸识别
    fr = FaceRecognition(
        face_det_kmodel_path,
        face_reg_kmodel_path,
        det_input_size=face_det_input_size,
        reg_input_size=face_reg_input_size,
        database_dir=database_dir,
        anchors=anchors,
        confidence_threshold=face_confidence_threshold,
        nms_threshold=face_nms_threshold,
        face_recognition_threshold=face_recognition_threshold,
        rgb888p_size=rgb888p_size,
        display_size=display_size,
    )

    # 初始化头盔检测
    yolo = YOLOv8(
        task_type="detect",
        mode="video",
        kmodel_path=helmet_kmodel_path,
        labels=helmet_labels,
        rgb888p_size=rgb888p_size,
        model_input_size=helmet_input_size,
        display_size=display_size,
        conf_thresh=helmet_conf_threshold,
        nms_thresh=helmet_nms_threshold,
        max_boxes_num=50,
        debug_mode=0,
    )
    yolo.config_preprocess()

    # 隐藏 Boosting Please Wait
    pl.osd_img.clear()
    pl.show_image()

    timer = HelmetTimeTracker()

    # 初始化触摸
    tp = TOUCH(0)

    # 心跳定时器
    heartbeat_interval = 30000  # 30秒
    last_heartbeat_time = utime.ticks_ms()

    # 报警去重（避免同一人员重复报警）
    last_alert_person = None
    last_alert_time = 0
    alert_cooldown = 5000  # 5秒冷却时间

    while True:
        with ScopedTiming("total", 1):
            # ============ 心跳检测 ============
            current_time = utime.ticks_ms()
            if http_client and utime.ticks_diff(current_time, last_heartbeat_time) > heartbeat_interval:
                last_heartbeat_time = current_time
                print("\n[Heartbeat] 发送心跳包...")
                result = http_client.heartbeat()
                print("[Heartbeat] 心跳响应: {}\n".format(result))

            # 检查触摸输入
            points = tp.read(1)
            for point in points:
                if point.event == TOUCH.EVENT_DOWN:
                    if point.x < SCREEN_WIDTH // 2:
                        # 左半屏: 相机模式
                        run_camera_mode(pl)
                    else:
                        # 右半屏: 人脸注册模式
                        run_registration_mode(
                            pl,
                            fr,
                            yolo,
                            face_det_kmodel_path,
                            face_reg_kmodel_path,
                            anchors,
                            face_det_input_size,
                            face_reg_input_size,
                            rgb888p_size,
                            display_size,
                            database_dir,
                            database_img_dir,
                            http_client,
                        )

            img = pl.get_frame()

            det_boxes, recg_res = fr.run(img)
            helmet_res = yolo.run(img)

            pl.osd_img.clear()

            # 显示标题栏
            pl.osd_img.draw_rectangle(
                (150, 12, 500, 38), (0, 0, 0), alpha=180, fill=True, corner_radius=8
            )
            pl.osd_img.draw_string_advanced(
                230, 15, 32, "Helmet Detection System", (255, 255, 255)
            )
            present_names = []

            if det_boxes:
                for i, det in enumerate(det_boxes):
                    face_box = det[:4]
                    face_box_disp = scale_rect(face_box, fr.rgb888p_size, display_size)
                    recg_text = recg_res[i] if i < len(recg_res) else "unknown"
                    name = parse_name_from_recg(recg_text)
                    display_name = name if name else "unknown"

                    # 绘制人脸框
                    pl.osd_img.draw_rectangle(
                        face_box_disp[0],
                        face_box_disp[1],
                        face_box_disp[2],
                        face_box_disp[3],
                        color=(255, 0, 0, 255),
                        thickness=4,
                    )
                    pl.osd_img.draw_string_advanced(
                        face_box_disp[0],
                        face_box_disp[1],
                        32,
                        display_name,
                        color=(255, 255, 0, 0),
                    )

                    track_this = False
                    if name:
                        track_this = len(target_names) == 0 or name in target_names
                    elif show_unknown:
                        track_this = True

                    if track_this:
                        status = get_helmet_status(
                            face_box_disp,
                            helmet_res,
                            helmet_labels,
                            "helmet",
                            "no_helmet",
                            display_size,
                        )
                        now_ms = utime.ticks_ms()
                        key_name = name if name else "unknown"
                        timer.update(key_name, status, now_ms)
                        present_names.append(key_name)
                        status_text = timer.format_status(key_name, status)
                        color = (
                            (0, 255, 0, 255) if status == "helmet" else (255, 0, 0, 255)
                        )
                        if status == "unknown":
                            color = (255, 255, 0, 255)
                        pl.osd_img.draw_string_advanced(
                            face_box_disp[0],
                            face_box_disp[1] + 32,
                            24,
                            status_text,
                            color=color,
                        )

                        # ============ 头盔检测报警上报 ============
                        if status == "no_helmet" and name and http_client:
                            current_alert_time = utime.ticks_ms()
                            # 去重：同一人在冷却时间内不重复报警
                            should_alert = False
                            if last_alert_person != name:
                                should_alert = True
                            elif utime.ticks_diff(current_alert_time, last_alert_time) > alert_cooldown:
                                should_alert = True

                            if should_alert:
                                last_alert_person = name
                                last_alert_time = current_alert_time
                                # 发送报警请求（模拟数据）
                                photo_data = "base64_placeholder"  # 实际应抓拍当前帧
                                print("\n" + "!" * 50)
                                print("[Alert] 检测到未佩戴头盔! 正在上报服务器...")
                                print("[Alert] 姓名: {}".format(name))
                                print("[Alert] 状态: no_helmet")
                                result = http_client.send_alert(
                                    photo_name=name,
                                    status="no_helmet",
                                    photo_data=photo_data,
                                    confidence=0.85
                                )
                                print("[Alert] 服务器响应: {}".format(result))
                                print("!" * 50 + "\n")

            timer.mark_absent(present_names)
            pl.show_image()
            gc.collect()

    fr.face_det.deinit()
    fr.face_reg.deinit()
    yolo.deinit()
    pl.destroy()
