"""
工地安全管理系统 - LVGL主界面
"""
from media.display import *
from media.media import *
from machine import TOUCH
import time, os, gc
import lvgl as lv
import image

# 屏幕分辨率
DISPLAY_WIDTH = ALIGN_UP(800, 16)
DISPLAY_HEIGHT = 480

# 全局变量
disp_img1 = None
disp_img2 = None


def print_menu_option(option_name):
    """打印菜单选项（调试用）"""
    print(f"[菜单选择] {option_name}")


def launch_camera(event):
    """启动相机功能"""
    print_menu_option("相机 - 启动 sim_cam.py")
    # 调用子功能
    import examples.utils.app.sim_cam as sim_cam


def launch_face_registration(event):
    """启动人脸录入功能"""
    print_menu_option("人脸录入 - 待实现")
    # TODO: 启动 sim_cam.py + face_regis.py 集成功能


def launch_helmet_monitor(event):
    """启动安全帽监控功能"""
    print_menu_option("安全帽监控 - 待实现")
    # TODO: 启动 helmet_time.py


def disp_drv_flush_cb(disp_drv, area, color):
    """显示驱动刷新回调"""
    global disp_img1, disp_img2

    if disp_drv.flush_is_last() == True:
        if disp_img1.virtaddr() == uctypes.addressof(color.__dereference__()):
            Display.show_image(disp_img1)
        else:
            Display.show_image(disp_img2)

    disp_drv.flush_ready()


class TouchInput:
    """触摸输入类"""
    def __init__(self):
        self.state = lv.INDEV_STATE.RELEASED
        self.indev_drv = lv.indev_create()
        self.indev_drv.set_type(lv.INDEV_TYPE.POINTER)
        self.indev_drv.set_read_cb(self.callback)
        self.touch = TOUCH(0)

    def callback(self, driver, data):
        x, y, state = 0, 0, lv.INDEV_STATE.RELEASED
        tp = self.touch.read(1)
        if len(tp):
            x, y, event = tp[0].x, tp[0].y, tp[0].event
            if event == 2 or event == 3:  # 按下事件
                state = lv.INDEV_STATE.PRESSED
        data.point = lv.point_t({'x': x, 'y': y})
        data.state = state


def display_init():
    """初始化显示"""
    Display.init(Display.ST7701, width=800, height=480, to_ide=True)
    MediaManager.init()


def display_deinit():
    """反初始化显示"""
    os.exitpoint(os.EXITPOINT_ENABLE_SLEEP)
    time.sleep_ms(50)
    Display.deinit()
    MediaManager.deinit()


def lvgl_init():
    """初始化LVGL"""
    global disp_img1, disp_img2

    lv.init()
    disp_drv = lv.disp_create(DISPLAY_WIDTH, DISPLAY_HEIGHT)
    disp_drv.set_flush_cb(disp_drv_flush_cb)
    disp_img1 = image.Image(DISPLAY_WIDTH, DISPLAY_HEIGHT, image.BGRA8888)
    disp_img2 = image.Image(DISPLAY_WIDTH, DISPLAY_HEIGHT, image.BGRA8888)
    disp_drv.set_draw_buffers(
        disp_img1.bytearray(),
        disp_img2.bytearray(),
        disp_img1.size(),
        lv.DISP_RENDER_MODE.DIRECT
    )
    # 初始化触摸
    TouchInput()


def lvgl_deinit():
    """反初始化LVGL"""
    global disp_img1, disp_img2
    lv.deinit()
    del disp_img1
    del disp_img2


def create_button(parent, text, y_pos, callback):
    """创建功能按钮"""
    # 按钮容器
    btn = lv.btn(parent)
    btn.set_width(300)
    btn.set_height(80)
    btn.set_pos(250, y_pos)
    btn.set_style_bg_color(lv.color_hex(0x2196F3), lv.PART.MAIN | lv.STATE.DEFAULT)
    btn.set_style_bg_opa(255, lv.PART.MAIN | lv.STATE.DEFAULT)
    btn.set_style_shadow_width(10, lv.PART.MAIN | lv.STATE.DEFAULT)
    btn.set_style_shadow_color(lv.color_hex(0x000000), lv.PART.MAIN | lv.STATE.DEFAULT)
    btn.set_style_shadow_opa(50, lv.PART.MAIN | lv.STATE.DEFAULT)
    btn.set_style_shadow_ofs_y(5, lv.PART.MAIN | lv.STATE.DEFAULT)
    btn.add_event(callback, lv.EVENT.CLICKED, None)

    # 按钮文字
    label = lv.label(btn)
    label.set_text(text)
    label.set_style_text_color(lv.color_hex(0xFFFFFF), lv.PART.MAIN)
    label.center()

    return btn


def user_gui_init():
    """初始化用户界面"""
    screen = lv.scr_act()
    screen.set_style_bg_color(lv.color_hex(0x1A1A2E), lv.PART.MAIN)
    screen.set_style_bg_opa(255, lv.PART.MAIN)

    # 系统标题
    title = lv.label(screen)
    title.set_text("Construction Site Safety System")
    title.set_style_text_color(lv.color_hex(0xFFD700), lv.PART.MAIN)  # 金色
    title.align(lv.ALIGN.TOP_MID, 0, 40)

    # 计算按钮起始位置
    button_start_y = 130
    button_spacing = 100

    # 创建三个功能按钮
    create_button(screen, "Helment Detection", button_start_y, launch_helmet_monitor)
    create_button(screen, "Face Registor", button_start_y + button_spacing, launch_face_registration)
    create_button(screen, "Light Camera", button_start_y + button_spacing * 2, launch_camera)

    # 版本信息
    version = lv.label(screen)
    version.set_text("v1.0")
    version.set_style_text_color(lv.color_hex(0x888888), lv.PART.MAIN)
    version.align(lv.ALIGN.BOTTOM_MID, 0, -30)

    print("主界面创建完成")
    print("按钮: 安全帽监控 | 人脸录入 | 相机")


def main():
    print("=" * 50)
    print("工地安全管理系统 - LVGL主界面")
    print("=" * 50)

    os.exitpoint(os.EXITPOINT_ENABLE)
    try:
        display_init()
        lvgl_init()
        user_gui_init()

        while True:
            time.sleep_ms(lv.task_handler())

    except BaseException as e:
        import sys
        sys.print_exception(e)
    finally:
        lvgl_deinit()
        display_deinit()
        gc.collect()


if __name__ == "__main__":
    main()
