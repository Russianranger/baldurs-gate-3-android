package ch.plum.bg3;

import android.app.Activity;
import android.content.SharedPreferences;
import android.graphics.Color;
import android.os.Build;
import android.os.Bundle;
import android.util.DisplayMetrics;
import android.view.Display;
import android.view.Gravity;
import android.view.InputDevice;
import android.view.KeyEvent;
import android.view.MotionEvent;
import android.view.Surface;
import android.view.SurfaceHolder;
import android.view.SurfaceView;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowManager;
import android.widget.FrameLayout;

public class Bg3Activity extends Activity implements SurfaceHolder.Callback {
    static {
        System.loadLibrary("bg3port");
    }

    static native void nativeStart(String gameDir, String userDir, int maxW, int maxH, Surface surface);
    static native void nativeSetEnv(String key, String value);
    static native void nativeSurfaceChanged(Surface surface, int w, int h);
    static native void nativeSurfaceDestroyed();
    static native void nativeStop();
    static native void nativeControllerButton(int button, boolean down);
    static native void nativeControllerAxis(int axis, int value16);
    static native void nativeMouseEvent(int x, int y, int button, boolean down, boolean isMotion);
    static native void nativeKeyEvent(int scancode, int keycode, boolean down);
    static native void nativeTrimMemory(int level);

    private SurfaceView surfaceView;
    private PadView padView;
    private int maxW = 1280;
    private int maxH = 720;
    private float targetRefreshHz = 60f;
    private boolean started = false;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            WindowManager.LayoutParams lp = getWindow().getAttributes();
            lp.layoutInDisplayCutoutMode = WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES;
            getWindow().setAttributes(lp);
        }
        hideSystemUi();

        SharedPreferences prefs = getSharedPreferences(Launcher.PREFS, MODE_PRIVATE);
        CustomDriverManager drvMgr = new CustomDriverManager(this, prefs);
        String drvMode = drvMgr.getMode();
        nativeSetEnv("BG3_VK_DRIVER", drvMode);
        nativeSetEnv("BG3_CACHE_DIR", getCacheDir().getAbsolutePath());
        nativeSetEnv("BG3_USER_DIR", Launcher.userDir(this).getAbsolutePath());
        if ("custom".equals(drvMode) && drvMgr.hasInstalled()) {
            nativeSetEnv("BG3_VK_DRIVER_DIR", drvMgr.getDir());
            nativeSetEnv("BG3_VK_DRIVER_LIB", drvMgr.getLib());
            nativeSetEnv("BG3_VK_DRIVER_NAME", drvMgr.getName());
        } else {
            nativeSetEnv("BG3_VK_DRIVER_DIR", "");
            nativeSetEnv("BG3_VK_DRIVER_LIB", "");
            nativeSetEnv("BG3_VK_DRIVER_NAME", "");
        }
        int preset = prefs.getInt(Launcher.PREF_PERF_PRESET, SaveManager.PRESET_PERF_60);
        int mode = prefs.getInt(Launcher.PREF_RES_MODE, 0);
        int aspectMode = prefs.getInt(Launcher.PREF_ASPECT_MODE, 0); // 0=native, 1=stretch 16:9, 2=fit 16:9
        DisplayMetrics dm = new DisplayMetrics();
        getWindowManager().getDefaultDisplay().getRealMetrics(dm);
        int dispW = Math.max(dm.widthPixels, dm.heightPixels);
        int dispH = Math.max(1, Math.min(dm.widthPixels, dm.heightPixels));
        if (mode == 2) { maxH = 1080; }
        else if (mode == 1) { maxH = 900; }
        else { maxH = 720; }
        if (aspectMode == 0) {
            // Native screen aspect ratio (no black bars, no stretching; clamped safely to [5:4..21:9] & mult of 16)
            float ratio = Math.max(1.25f, Math.min(2.40f, (float) dispW / (float) dispH));
            maxW = Math.max(640, ((Math.round(maxH * ratio) + 8) / 16) * 16);
        } else {
            maxW = (mode == 2) ? 1920 : (mode == 1 ? 1600 : 1280);
        }

        SaveManager.applyPerformancePreset(this, preset, maxW, maxH);
        nativeSetEnv("BG3_PRESENT_MODE", "fifo");
        nativeSetEnv("BG3_CVRS", "0");
        nativeSetEnv("BG3_FAST_DITHER", "0");
        nativeSetEnv("BG3_FPS_CAP", preset == SaveManager.PRESET_CUSTOM ? "0" : "60");
        nativeSetEnv("BG3_STEAMDECK", preset == SaveManager.PRESET_CUSTOM ? "1" : "0");
        nativeSetEnv("BG3_SWAP_RB", prefs.getBoolean(Launcher.PREF_SWAP_RB, false) ? "1" : "0");
        targetRefreshHz = (preset == SaveManager.PRESET_CUSTOM) ? 120f : 60f;
        requestTargetRefreshRate(targetRefreshHz);

        FrameLayout root = new FrameLayout(this);
        root.setBackgroundColor(Color.BLACK);

        surfaceView = new SurfaceView(this);
        surfaceView.getHolder().setFixedSize(maxW, maxH);
        surfaceView.getHolder().addCallback(this);
        surfaceView.setOnTouchListener((v, ev) -> handleTouchMouse(v, ev));
        FrameLayout.LayoutParams svLp;
        if (aspectMode == 2) {
            // 16:9 Fit (Letterbox / Pillarbox without distortion)
            float targetRatio = 16.0f / 9.0f;
            float dispRatio = (float) dispW / (float) dispH;
            int fitW = dispW;
            int fitH = dispH;
            if (dispRatio > targetRatio) {
                fitW = Math.round(dispH * targetRatio);
            } else {
                fitH = Math.round(dispW / targetRatio);
            }
            svLp = new FrameLayout.LayoutParams(fitW, fitH, Gravity.CENTER);
        } else {
            svLp = new FrameLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT);
        }
        root.addView(surfaceView, svLp);

        padView = new PadView(this);
        if (hasPhysicalGamepad()) {
            padView.hideForHardwarePad();
        }
        root.addView(padView, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        setContentView(root);
    }

    private static boolean hasPhysicalGamepad() {
        for (int id : InputDevice.getDeviceIds()) {
            InputDevice dev = InputDevice.getDevice(id);
            if (dev == null) continue;
            int src = dev.getSources();
            if ((src & InputDevice.SOURCE_GAMEPAD) == InputDevice.SOURCE_GAMEPAD
                    || (src & InputDevice.SOURCE_JOYSTICK) == InputDevice.SOURCE_JOYSTICK) {
                return true;
            }
        }
        return false;
    }

    private void requestTargetRefreshRate(float targetHz) {
        try {
            Display disp = (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R)
                    ? getDisplay()
                    : getWindowManager().getDefaultDisplay();
            if (disp == null) return;
            Display.Mode best = null;
            float bestDiff = Float.MAX_VALUE;
            for (Display.Mode m : disp.getSupportedModes()) {
                float diff = Math.abs(m.getRefreshRate() - targetHz);
                if (best == null || diff < bestDiff) {
                    best = m;
                    bestDiff = diff;
                }
            }
            if (best != null) {
                WindowManager.LayoutParams lp = getWindow().getAttributes();
                lp.preferredDisplayModeId = best.getModeId();
                getWindow().setAttributes(lp);
            }
        } catch (Throwable ignored) {}
    }

    private void applySurfaceFrameRate(Surface surf) {
        if (surf == null) return;
        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                surf.setFrameRate(targetRefreshHz, Surface.FRAME_RATE_COMPATIBILITY_DEFAULT,
                        Surface.CHANGE_FRAME_RATE_ALWAYS);
            } else if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                surf.setFrameRate(targetRefreshHz, Surface.FRAME_RATE_COMPATIBILITY_DEFAULT);
            }
        } catch (Throwable ignored) {}
    }

    private void hideSystemUi() {
        getWindow().getDecorView().setSystemUiVisibility(
                View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY
                        | View.SYSTEM_UI_FLAG_FULLSCREEN
                        | View.SYSTEM_UI_FLAG_HIDE_NAVIGATION
                        | View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN
                        | View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION
                        | View.SYSTEM_UI_FLAG_LAYOUT_STABLE);
    }

    @Override
    public void onWindowFocusChanged(boolean hasFocus) {
        super.onWindowFocusChanged(hasFocus);
        if (hasFocus) hideSystemUi();
    }

    @Override
    public void surfaceCreated(SurfaceHolder holder) {
        applySurfaceFrameRate(holder.getSurface());
        if (!started) {
            started = true;
            nativeStart(Launcher.gameDir(this).getAbsolutePath(),
                    Launcher.userDir(this).getAbsolutePath(),
                    maxW, maxH, holder.getSurface());
        } else {
            nativeSurfaceChanged(holder.getSurface(), surfaceView.getWidth(), surfaceView.getHeight());
        }
    }

    @Override
    public void surfaceChanged(SurfaceHolder holder, int format, int width, int height) {
        nativeSurfaceChanged(holder.getSurface(), width, height);
    }

    @Override
    public void surfaceDestroyed(SurfaceHolder holder) {
        nativeSurfaceDestroyed();
    }

    @Override
    protected void onDestroy() {
        nativeStop();
        super.onDestroy();
    }

    @Override
    public void onTrimMemory(int level) {
        super.onTrimMemory(level);
        if (started) {
            nativeTrimMemory(level);
        }
    }

    private boolean handleTouchMouse(View v, MotionEvent ev) {
        int vw = Math.max(1, v.getWidth());
        int vh = Math.max(1, v.getHeight());
        int mx = Math.round(ev.getX() * maxW / vw);
        int my = Math.round(ev.getY() * maxH / vh);
        int action = ev.getActionMasked();
        if (action == MotionEvent.ACTION_DOWN) {
            nativeMouseEvent(mx, my, 1, true, true);
            nativeMouseEvent(mx, my, 1, true, false);
            return true;
        } else if (action == MotionEvent.ACTION_POINTER_DOWN && ev.getPointerCount() == 2) {
            nativeMouseEvent(mx, my, 3, true, false);
            return true;
        } else if (action == MotionEvent.ACTION_MOVE) {
            nativeMouseEvent(mx, my, 1, true, true);
            return true;
        } else if (action == MotionEvent.ACTION_UP) {
            nativeMouseEvent(mx, my, 1, false, false);
            return true;
        } else if (action == MotionEvent.ACTION_POINTER_UP && ev.getPointerCount() == 2) {
            nativeMouseEvent(mx, my, 3, false, false);
            return true;
        }
        return false;
    }

    /* Map Android Gamepad KeyCodes -> SDL2 SDL_GameControllerButton enum */
    private static int mapGamepadButton(int keyCode) {
        switch (keyCode) {
            case KeyEvent.KEYCODE_BUTTON_A: return 0;      // SDL_CONTROLLER_BUTTON_A
            case KeyEvent.KEYCODE_BUTTON_B: return 1;      // B
            case KeyEvent.KEYCODE_BUTTON_X: return 2;      // X
            case KeyEvent.KEYCODE_BUTTON_Y: return 3;      // Y
            case KeyEvent.KEYCODE_BUTTON_SELECT: return 4; // BACK
            case KeyEvent.KEYCODE_BUTTON_MODE: return 5;   // GUIDE
            case KeyEvent.KEYCODE_BUTTON_START: return 6;  // START
            case KeyEvent.KEYCODE_BUTTON_THUMBL: return 7; // LEFTSTICK
            case KeyEvent.KEYCODE_BUTTON_THUMBR: return 8; // RIGHTSTICK
            case KeyEvent.KEYCODE_BUTTON_L1: return 9;     // LEFTSHOULDER
            case KeyEvent.KEYCODE_BUTTON_R1: return 10;    // RIGHTSHOULDER
            case KeyEvent.KEYCODE_DPAD_UP: return 11;      // DPAD_UP
            case KeyEvent.KEYCODE_DPAD_DOWN: return 12;    // DPAD_DOWN
            case KeyEvent.KEYCODE_DPAD_LEFT: return 13;    // DPAD_LEFT
            case KeyEvent.KEYCODE_DPAD_RIGHT: return 14;   // DPAD_RIGHT
            default: return -1;
        }
    }

    private static int axis16(float v) {
        if (Math.abs(v) < 0.08f) return 0;
        return Math.max(-32767, Math.min(32767, Math.round(v * 32767f)));
    }

    @Override
    public boolean dispatchKeyEvent(KeyEvent event) {
        int src = event.getSource();
        boolean isPad = (src & InputDevice.SOURCE_GAMEPAD) == InputDevice.SOURCE_GAMEPAD
                || (src & InputDevice.SOURCE_DPAD) == InputDevice.SOURCE_DPAD
                || (src & InputDevice.SOURCE_JOYSTICK) == InputDevice.SOURCE_JOYSTICK;
        int btn = mapGamepadButton(event.getKeyCode());
        if (btn >= 0 && (isPad || event.getKeyCode() >= KeyEvent.KEYCODE_BUTTON_A)) {
            if (padView != null) padView.hideForHardwarePad();
            if (event.getRepeatCount() == 0) {
                nativeControllerButton(btn, event.getAction() == KeyEvent.ACTION_DOWN);
            }
            return true;
        }
        if (event.getKeyCode() == KeyEvent.KEYCODE_BUTTON_L2) {
            if (padView != null) padView.hideForHardwarePad();
            nativeControllerAxis(4, event.getAction() == KeyEvent.ACTION_DOWN ? 32767 : 0);
            return true;
        }
        if (event.getKeyCode() == KeyEvent.KEYCODE_BUTTON_R2) {
            if (padView != null) padView.hideForHardwarePad();
            nativeControllerAxis(5, event.getAction() == KeyEvent.ACTION_DOWN ? 32767 : 0);
            return true;
        }
        if (event.getKeyCode() == KeyEvent.KEYCODE_ESCAPE || event.getKeyCode() == KeyEvent.KEYCODE_BACK) {
            if (event.getRepeatCount() == 0) {
                nativeKeyEvent(41, 27, event.getAction() == KeyEvent.ACTION_DOWN);
            }
            return true;
        }
        return super.dispatchKeyEvent(event);
    }

    @Override
    public boolean dispatchGenericMotionEvent(MotionEvent ev) {
        if ((ev.getSource() & InputDevice.SOURCE_JOYSTICK) != 0 && ev.getAction() == MotionEvent.ACTION_MOVE) {
            if (padView != null) padView.hideForHardwarePad();
            nativeControllerAxis(0, axis16(ev.getAxisValue(MotionEvent.AXIS_X)));
            nativeControllerAxis(1, axis16(ev.getAxisValue(MotionEvent.AXIS_Y)));
            nativeControllerAxis(2, axis16(ev.getAxisValue(MotionEvent.AXIS_Z)));
            nativeControllerAxis(3, axis16(ev.getAxisValue(MotionEvent.AXIS_RZ)));
            float lt = Math.max(ev.getAxisValue(MotionEvent.AXIS_LTRIGGER), ev.getAxisValue(MotionEvent.AXIS_BRAKE));
            float rt = Math.max(ev.getAxisValue(MotionEvent.AXIS_RTRIGGER), ev.getAxisValue(MotionEvent.AXIS_GAS));
            nativeControllerAxis(4, Math.round(Math.max(0f, Math.min(1f, lt)) * 32767f));
            nativeControllerAxis(5, Math.round(Math.max(0f, Math.min(1f, rt)) * 32767f));
            float hx = ev.getAxisValue(MotionEvent.AXIS_HAT_X);
            float hy = ev.getAxisValue(MotionEvent.AXIS_HAT_Y);
            nativeControllerButton(13, hx < -0.5f);
            nativeControllerButton(14, hx > 0.5f);
            nativeControllerButton(11, hy < -0.5f);
            nativeControllerButton(12, hy > 0.5f);
            return true;
        }
        return super.dispatchGenericMotionEvent(ev);
    }
}
