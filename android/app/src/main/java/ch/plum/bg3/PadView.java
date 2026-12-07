package ch.plum.bg3;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.view.MotionEvent;
import android.view.View;

/**
 * Lightweight translucent virtual gamepad overlay that automatically hides as
 * soon as a physical gamepad (e.g. AYN Odin 3 built-in controller) is used.
 */
public class PadView extends View {
    private boolean hiddenByHardware = false;
    private final Paint ringPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint fillPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint textPaint = new Paint(Paint.ANTI_ALIAS_FLAG);

    private int stickPtr = -1;
    private float stickDx = 0f, stickDy = 0f;

    public PadView(Context ctx) {
        super(ctx);
        ringPaint.setStyle(Paint.Style.STROKE);
        ringPaint.setStrokeWidth(3f);
        ringPaint.setColor(Color.argb(110, 230, 194, 122));
        fillPaint.setStyle(Paint.Style.FILL);
        fillPaint.setColor(Color.argb(55, 20, 18, 26));
        textPaint.setColor(Color.argb(180, 240, 225, 190));
        textPaint.setTextAlign(Paint.Align.CENTER);
        textPaint.setTextSize(34f);
    }

    public void hideForHardwarePad() {
        if (!hiddenByHardware) {
            hiddenByHardware = true;
            setVisibility(GONE);
        }
    }

    @Override
    protected void onDraw(Canvas c) {
        if (hiddenByHardware) return;
        int w = getWidth(), h = getHeight();
        float r = Math.min(w, h) * 0.13f;
        float lx = r * 1.45f, ly = h - r * 1.45f;
        c.drawCircle(lx, ly, r, fillPaint);
        c.drawCircle(lx, ly, r, ringPaint);
        c.drawCircle(lx + stickDx * r * 0.6f, ly + stickDy * r * 0.6f, r * 0.38f, ringPaint);

        float br = r * 0.42f;
        float bx = w - r * 1.45f, by = h - r * 1.45f;
        drawBtn(c, bx, by + br * 1.35f, br, "A");
        drawBtn(c, bx + br * 1.35f, by, br, "B");
        drawBtn(c, bx - br * 1.35f, by, br, "X");
        drawBtn(c, bx, by - br * 1.35f, br, "Y");
    }

    private void drawBtn(Canvas c, float cx, float cy, float r, String label) {
        c.drawCircle(cx, cy, r, fillPaint);
        c.drawCircle(cx, cy, r, ringPaint);
        c.drawText(label, cx, cy + 12f, textPaint);
    }

    @Override
    public boolean onTouchEvent(MotionEvent ev) {
        if (hiddenByHardware) return false;
        int w = getWidth(), h = getHeight();
        float r = Math.min(w, h) * 0.13f;
        float lx = r * 1.45f, ly = h - r * 1.45f;
        float br = r * 0.42f;
        float bx = w - r * 1.45f, by = h - r * 1.45f;

        int action = ev.getActionMasked();
        int idx = ev.getActionIndex();
        int id = ev.getPointerId(idx);
        float x = ev.getX(idx), y = ev.getY(idx);

        if (action == MotionEvent.ACTION_DOWN || action == MotionEvent.ACTION_POINTER_DOWN) {
            if (Math.hypot(x - lx, y - ly) <= r * 1.35f && stickPtr == -1) {
                stickPtr = id;
                updateStick(x - lx, y - ly, r);
                return true;
            }
            int btn = hitFaceBtn(x, y, bx, by, br);
            if (btn >= 0) {
                Bg3Activity.nativeControllerButton(btn, true);
                return true;
            }
            return false;
        } else if (action == MotionEvent.ACTION_MOVE) {
            if (stickPtr != -1) {
                int pi = ev.findPointerIndex(stickPtr);
                if (pi >= 0) {
                    updateStick(ev.getX(pi) - lx, ev.getY(pi) - ly, r);
                    return true;
                }
            }
            return false;
        } else if (action == MotionEvent.ACTION_UP || action == MotionEvent.ACTION_POINTER_UP || action == MotionEvent.ACTION_CANCEL) {
            if (id == stickPtr) {
                stickPtr = -1;
                stickDx = 0f;
                stickDy = 0f;
                Bg3Activity.nativeControllerAxis(0, 0);
                Bg3Activity.nativeControllerAxis(1, 0);
                invalidate();
                return true;
            }
            int btn = hitFaceBtn(x, y, bx, by, br);
            if (btn >= 0) {
                Bg3Activity.nativeControllerButton(btn, false);
                return true;
            }
        }
        return false;
    }

    private void updateStick(float dx, float dy, float r) {
        float dist = (float) Math.hypot(dx, dy);
        if (dist > r) { dx = dx * r / dist; dy = dy * r / dist; }
        stickDx = dx / r;
        stickDy = dy / r;
        Bg3Activity.nativeControllerAxis(0, Math.round(stickDx * 32767f));
        Bg3Activity.nativeControllerAxis(1, Math.round(stickDy * 32767f));
        invalidate();
    }

    private static int hitFaceBtn(float x, float y, float bx, float by, float br) {
        float hit = br * 1.2f;
        if (Math.hypot(x - bx, y - (by + br * 1.35f)) <= hit) return 0; // A
        if (Math.hypot(x - (bx + br * 1.35f), y - by) <= hit) return 1; // B
        if (Math.hypot(x - (bx - br * 1.35f), y - by) <= hit) return 2; // X
        if (Math.hypot(x - bx, y - (by - br * 1.35f)) <= hit) return 3; // Y
        return -1;
    }
}
