# Camera 示例 - 支持拍照和视频录制
import time  # type: ignore
import uos  # type: ignore
import sys
import image  # type: ignore

from media.sensor import *  # type: ignore
from media.display import *  # type: ignore
from media.media import *  # type: ignore
from machine import TOUCH, LED  # type: ignore

sensor = None
# 拍照指示灯
photo_led = LED("LED_BLUE")

# 屏幕分辨率
SCREEN_WIDTH = 800
SCREEN_HEIGHT = 480

# 九宫格分割线
X_LINES = [266, 532]
Y_LINES = [160, 320]

# 图片保存目录
IMAGE_DIR = "/sdcard/examples/utils/db_img"

# 拍照模式：True=彩色, False=黑白
is_color_mode = True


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
    """判断是否为中心区域（整个格子）"""
    return col == 1 and row == 1


def is_bottom_center(col, row):
    """判断是否为下方中央区域（返回功能预留）"""
    return col == 1 and row == 2


def go_back():
    """
    返回上一层的处理函数（预留功能）
    可根据实际需求扩展：
    - 退出当前界面
    - 返回主菜单
    - 关闭应用等
    """
    print("返回上一层 - go_back() 被调用")
    # TODO: 根据实际需求实现返回逻辑
    return True


def draw_focus_effect(img):
    """绘制对焦效果 - 中央黄色矩形框和文字"""
    img.draw_rectangle((373, 213, 53, 53), (255, 255, 0), thickness=3)
    img.draw_string_advanced(352, 170, 32, "FOCUS", (255, 255, 0))


def take_photo(sensor_obj, color_mode):
    """拍照并保存 - 显示Steady同时展示实时画面，等待1秒再拍摄"""
    try:
        # 点亮LED
        photo_led.on()

        steady_start = time.ticks_ms()

        # 等待1秒，同时显示实时画面和Steady提示
        while time.ticks_diff(time.ticks_ms(), steady_start) < 1000:
            os.exitpoint()  # type: ignore

            # 获取实时画面
            steady_img = sensor_obj.snapshot(chn=CAM_CHN_ID_2)  # type: ignore
            if not color_mode:
                steady_img = steady_img.to_grayscale()

            # 绘制Steady提示
            steady_img.draw_string_advanced(345, 170, 32, "Steady...", (255, 255, 0))
            Display.show_image(steady_img, layer=Display.LAYER_OSD1)  # type: ignore

        # 实际拍照
        try:
            uos.listdir(IMAGE_DIR)
        except:
            uos.mkdir(IMAGE_DIR)

        img = sensor_obj.snapshot(chn=CAM_CHN_ID_2)  # type: ignore
        if not color_mode:
            img = img.to_grayscale()

        timestamp = time.time_ns()
        suffix = "color" if color_mode else "bw"
        filename = f"{IMAGE_DIR}/photo_{suffix}_{timestamp}.jpg"
        img.save(filename, quality=90)
        print(f"照片已保存: {filename}")

        # 熄灭LED
        photo_led.off()

        # 拍照完成显示Capture Photo
        img.draw_string_advanced(295, 170, 32, "Capture Photo", (255, 255, 0))
        img.draw_rectangle((373, 213, 53, 53), (255, 255, 0), thickness=3)
        Display.show_image(img, layer=Display.LAYER_OSD1)  # type: ignore
        time.sleep_ms(500)
        return True
    except Exception as e:
        # 发生异常时也要确保LED熄灭
        photo_led.off()
        print(f"拍照失败: {e}")
        return False


try:
    print("camera_test")

    # 根据默认配置构建 Sensor 对象
    sensor = Sensor()  # type: ignore
    sensor.reset()

    # 设置通道 0
    sensor.set_framesize(width=800, height=480)
    sensor.set_pixformat(Sensor.YUV420SP)  # type: ignore
    bind_info = sensor.bind_info()
    Display.bind_layer(**bind_info, layer=Display.LAYER_VIDEO1)  # type: ignore

    # 设置通道 1
    sensor.set_framesize(width=800, height=480, chn=CAM_CHN_ID_1)  # type: ignore
    sensor.set_pixformat(Sensor.RGB565, chn=CAM_CHN_ID_1)  # type: ignore

    # 设置通道 2
    sensor.set_framesize(width=800, height=480, chn=CAM_CHN_ID_2)  # type: ignore
    sensor.set_pixformat(Sensor.RGB565, chn=CAM_CHN_ID_2)  # type: ignore
    sensor.set_hmirror(True)
    sensor.set_vflip(True)

    Display.init(Display.ST7701, to_ide=True, osd_num=2)  # type: ignore
    MediaManager.init()  # type: ignore
    sensor.run()
    tp = TOUCH(0)

    # 对焦效果控制
    focus_active = False
    focus_timer = 0

    while True:
        os.exitpoint()  # type: ignore

        img1 = sensor.snapshot(chn=CAM_CHN_ID_2)  # type: ignore

        # 根据模式转换为黑白
        if not is_color_mode:
            img1 = img1.to_grayscale(copy=True)

        points = tp.read()

        for point in points:
            if point.event == TOUCH.EVENT_DOWN:
                col, row = get_grid_position(point.x, point.y)
                print(f"触摸位置: ({point.x}, {point.y}), 九宫格位置: ({col}, {row})")

                if is_corner(col, row):
                    # 四角触发对焦效果
                    focus_active = True
                    focus_timer = 50
                    print("触发对焦效果")
                elif is_top_center(col, row):
                    # 上方中央切换彩色/黑白模式
                    is_color_mode = not is_color_mode
                    print(f"切换模式: {'彩色' if is_color_mode else '黑白'}")
                elif is_center(col, row):
                    # 中央区域 - 拍照
                    take_photo(sensor, is_color_mode)
                    img1 = sensor.snapshot(chn=CAM_CHN_ID_2)  # type: ignore
                    if not is_color_mode:
                        img1 = img1.to_grayscale(copy=True)
                elif is_bottom_center(col, row):
                    # 下方中央 - 返回功能
                    go_back()

        # 绘制对焦效果
        if focus_active and focus_timer > 0:
            draw_focus_effect(img1)
            focus_timer -= 1
        else:
            focus_active = False

        # 绘制九宫格线
        img1.draw_line(
            (0, Y_LINES[0], SCREEN_WIDTH, Y_LINES[0]), (255, 255, 255), thickness=1
        )
        img1.draw_line(
            (0, Y_LINES[1], SCREEN_WIDTH, Y_LINES[1]), (255, 255, 255), thickness=1
        )
        img1.draw_line(
            (X_LINES[0], 0, X_LINES[0], SCREEN_HEIGHT), (255, 255, 255), thickness=1
        )
        img1.draw_line(
            (X_LINES[1], 0, X_LINES[1], SCREEN_HEIGHT), (255, 255, 255), thickness=1
        )

        # 绘制中心十字标记
        img1.draw_cross(
            (SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2), (255, 255, 0), size=8, thickness=2
        )

        # 绘制模式指示器
        img1.draw_rectangle(
            (280, 50, 240, 45), (0, 0, 0), alpha=80, fill=True, corner_radius=15
        )
        if not is_color_mode:
            img1.draw_string_advanced(295, 58, 28, "To Coloured", (255, 255, 255))
        else:
            img1.draw_string_advanced(295, 58, 28, "To Black&White", (255, 255, 255))

        # 绘制应用名称（下方中央 - 返回功能）
        # 背景矩形
        img1.draw_rectangle(
            (280, 365, 240, 60), (0, 0, 0), alpha=80, fill=True, corner_radius=15
        )
        # Light Camera 文字
        img1.draw_string_advanced(312, 365, 28, "Light Camera", (255, 255, 255))
        # Back 文字
        img1.draw_string_advanced(352, 393, 28, "Back", (255, 255, 255))

        Display.show_image(img1, layer=Display.LAYER_OSD1)  # type: ignore

except KeyboardInterrupt as e:
    print("用户停止: ", e)
except BaseException as e:
    import sys

    sys.print_exception(e)
finally:
    # 停止 sensor
    if isinstance(sensor, Sensor):  # type: ignore
        sensor.stop()
    Display.deinit()  # type: ignore
    os.exitpoint(os.EXITPOINT_ENABLE_SLEEP)  # type: ignore
    time.sleep_ms(100)
    MediaManager.deinit()  # type: ignore
