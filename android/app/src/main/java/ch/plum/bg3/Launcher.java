package ch.plum.bg3;

import android.app.Activity;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.graphics.Color;
import android.graphics.Typeface;
import android.net.Uri;
import android.os.Bundle;
import android.view.Gravity;
import android.view.View;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.RadioButton;
import android.widget.RadioGroup;
import android.widget.ScrollView;
import android.widget.TextView;

import java.io.File;
import java.util.Locale;

public class Launcher extends Activity {
    public static final String PREFS = "bg3_prefs";
    public static final String PREF_RES_MODE = "res_mode"; // 0=720p, 1=900p, 2=1080p
    public static final String PREF_ASPECT_MODE = "aspect_mode"; // 0=native_fullscreen, 1=stretch_16_9, 2=fit_16_9
    public static final String PREF_PERF_PRESET = "perf_preset"; // 0=60fps, 1=balanced, 2=custom, 3=native_no_fsr
    public static final String PREF_SWAP_RB = "swap_rb"; // boolean: fix blue tint (R<->B channel swap on Turnip/Android 13)
    private static final int REQ_FOLDER = 1001;
    private static final int REQ_ZIP = 1002;
    private static final int REQ_DRIVER = 1003;
    private static final int REQ_IMPORT_SAVE = 1004;
    private static final int REQ_EXPORT_SAVE = 1005;
    private static final int REQ_EXPORT_LOG = 1006;

    private TextView statusView;
    private TextView helpView;
    private Button playBtn;
    private Button importFolderBtn;
    private Button importPackBtn;
    private Button clearCacheBtn;
    private Button aspectBtn;
    private Button presetBtn;
    private Button importSaveBtn;
    private Button exportSaveBtn;
    private Button driverBtn;
    private Button importDrvBtn;
    private Button removeDrvBtn;
    private Button swapRbBtn;
    private Button copyLogBtn;
    private Button exportLogBtn;
    private CustomDriverManager customDrivers;
    private ProgressBar progressBar;
    private RadioGroup resGroup;
    private volatile boolean busy = false;

    public static File gameDir(Context ctx) {
        File[] dirs = ctx.getExternalFilesDirs(null);
        File bestEmpty = null;
        long bestFree = -1;
        if (dirs != null) {
            for (File d : dirs) {
                if (d == null) continue;
                File g = new File(d, "game");
                if (new File(g, "bin/bg3").isFile() && new File(g, "Data/Engine.pak").isFile()) {
                    return g;
                }
                if (d.isDirectory() || d.mkdirs()) {
                    long free = d.getUsableSpace();
                    if (free > bestFree) {
                        bestFree = free;
                        bestEmpty = g;
                    }
                }
            }
        }
        if (bestEmpty != null) return bestEmpty;
        File base = ctx.getExternalFilesDir(null);
        if (base == null) base = ctx.getFilesDir();
        return new File(base, "game");
    }

    public static File userDir(Context ctx) {
        File base = ctx.getExternalFilesDir(null);
        if (base == null) base = ctx.getFilesDir();
        return new File(base, "user");
    }

    public static File jitCacheDir(Context ctx) {
        return new File(userDir(ctx), "jit_cache");
    }

    public static File obbDir(Context ctx) {
        File d = ctx.getObbDir();
        return d != null ? d : new File(userDir(ctx), "obb");
    }

    private static int countPaksAndSize(File dir, long[] bytesOut) {
        if (dir == null || !dir.isDirectory()) return 0;
        int n = 0;
        File[] list = dir.listFiles();
        if (list == null) return 0;
        for (File f : list) {
            if (f.isDirectory()) {
                n += countPaksAndSize(f, bytesOut);
            } else {
                bytesOut[0] += f.length();
                if (f.getName().endsWith(".pak")) n++;
            }
        }
        return n;
    }

    private static long dirSize(File f) {
        if (f == null || !f.exists()) return 0;
        if (f.isFile()) return f.length();
        long s = 0;
        File[] list = f.listFiles();
        if (list != null) {
            for (File c : list) s += dirSize(c);
        }
        return s;
    }

    private static void deleteRecursive(File f) {
        if (f == null || !f.exists()) return;
        if (f.isDirectory()) {
            File[] list = f.listFiles();
            if (list != null) {
                for (File c : list) deleteRecursive(c);
            }
        }
        //noinspection ResultOfMethodCallIgnored
        f.delete();
    }

    public static boolean hasGameData(Context ctx) {
        File gd = gameDir(ctx);
        return new File(gd, "bin/bg3").isFile() && new File(gd, "Data/Engine.pak").isFile();
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        ScrollView scroll = new ScrollView(this);
        scroll.setBackgroundColor(Color.parseColor("#111015"));
        scroll.setFillViewport(true);

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(48, 36, 48, 36);
        scroll.addView(root);

        TextView title = new TextView(this);
        title.setText(R.string.app_name);
        title.setTextColor(Color.parseColor("#E6C27A"));
        title.setTextSize(28);
        title.setTypeface(Typeface.SERIF, Typeface.BOLD);
        root.addView(title);

        TextView sub = new TextView(this);
        sub.setText(getString(BuildConfig.LAZY_JIT ? R.string.subtitle_lazy : R.string.subtitle_aot, BuildConfig.VERSION_NAME));
        sub.setTextColor(Color.parseColor("#B0A89E"));
        sub.setTextSize(14);
        sub.setPadding(0, 4, 0, 20);
        root.addView(sub);

        statusView = new TextView(this);
        statusView.setTextColor(Color.WHITE);
        statusView.setTextSize(15);
        statusView.setPadding(0, 0, 0, 14);
        root.addView(statusView);

        progressBar = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        progressBar.setMax(1000);
        progressBar.setVisibility(View.GONE);
        root.addView(progressBar);

        LinearLayout btnRow = new LinearLayout(this);
        btnRow.setOrientation(LinearLayout.HORIZONTAL);
        btnRow.setGravity(Gravity.CENTER_VERTICAL);
        btnRow.setPadding(0, 10, 0, 14);
        root.addView(btnRow);

        playBtn = makeButton(getString(R.string.btn_play), "#8B2222");
        playBtn.setOnClickListener(v -> launchGame());
        btnRow.addView(playBtn);

        importFolderBtn = makeButton(getString(R.string.btn_import_folder), "#2B2936");
        importFolderBtn.setOnClickListener(v -> {
            Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT_TREE);
            startActivityForResult(i, REQ_FOLDER);
        });
        btnRow.addView(importFolderBtn);

        importPackBtn = makeButton(getString(R.string.btn_import_pack), "#2B2936");
        importPackBtn.setOnClickListener(v -> {
            Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            i.addCategory(Intent.CATEGORY_OPENABLE);
            i.setType("*/*");
            startActivityForResult(i, REQ_ZIP);
        });
        btnRow.addView(importPackBtn);

        clearCacheBtn = makeButton("", "#2B2936");
        clearCacheBtn.setOnClickListener(v -> {
            deleteRecursive(jitCacheDir(this));
            refreshState();
            statusView.setText(R.string.status_jit_cache_cleared);
        });
        btnRow.addView(clearCacheBtn);

        TextView resLabel = new TextView(this);
        resLabel.setText(R.string.res_label);
        resLabel.setTextColor(Color.parseColor("#CFC7BA"));
        resLabel.setTextSize(14);
        resLabel.setPadding(0, 8, 0, 4);
        root.addView(resLabel);

        SharedPreferences prefs = getSharedPreferences(PREFS, MODE_PRIVATE);
        customDrivers = new CustomDriverManager(this, prefs);
        int savedMode = prefs.getInt(PREF_RES_MODE, 0);

        resGroup = new RadioGroup(this);
        resGroup.setOrientation(LinearLayout.HORIZONTAL);
        int[] labels = { R.string.res_720p, R.string.res_900p, R.string.res_1080p };
        for (int i = 0; i < labels.length; i++) {
            RadioButton rb = new RadioButton(this);
            rb.setId(100 + i);
            rb.setText(labels[i]);
            rb.setTextColor(Color.parseColor("#DDD7CE"));
            rb.setPadding(0, 0, 28, 0);
            resGroup.addView(rb);
        }
        resGroup.check(100 + Math.max(0, Math.min(2, savedMode)));
        resGroup.setOnCheckedChangeListener((g, id) -> {
            int mode = Math.max(0, Math.min(2, id - 100));
            prefs.edit().putInt(PREF_RES_MODE, mode).apply();
        });
        root.addView(resGroup);

        android.widget.HorizontalScrollView drvScroll = new android.widget.HorizontalScrollView(this);
        drvScroll.setHorizontalScrollBarEnabled(false);
        LinearLayout drvRow = new LinearLayout(this);
        drvRow.setOrientation(LinearLayout.HORIZONTAL);
        drvRow.setGravity(Gravity.CENTER_VERTICAL);
        drvRow.setPadding(0, 14, 0, 6);
        drvScroll.addView(drvRow);
        root.addView(drvScroll);

        driverBtn = makeButton("", "#2B2936");
        driverBtn.setOnClickListener(v -> cycleDriverMode());
        drvRow.addView(driverBtn);

        importDrvBtn = makeButton(getString(R.string.btn_import_driver), "#2B2936");
        importDrvBtn.setOnClickListener(v -> pickCustomDriver());
        drvRow.addView(importDrvBtn);

        removeDrvBtn = makeButton("", "#4A2525");
        removeDrvBtn.setOnClickListener(v -> {
            customDrivers.remove();
            updateDriverControls();
            statusView.setText(R.string.drv_removed);
        });
        drvRow.addView(removeDrvBtn);

        swapRbBtn = makeButton("", "#2B2936");
        swapRbBtn.setOnClickListener(v -> toggleSwapRb());
        drvRow.addView(swapRbBtn);

        android.widget.HorizontalScrollView perfScroll = new android.widget.HorizontalScrollView(this);
        perfScroll.setHorizontalScrollBarEnabled(false);
        LinearLayout perfRow = new LinearLayout(this);
        perfRow.setOrientation(LinearLayout.HORIZONTAL);
        perfRow.setGravity(Gravity.CENTER_VERTICAL);
        perfRow.setPadding(0, 8, 0, 4);
        perfScroll.addView(perfRow);
        root.addView(perfScroll);

        presetBtn = makeButton("", "#263B32");
        presetBtn.setOnClickListener(v -> cyclePerfPreset());
        perfRow.addView(presetBtn);

        aspectBtn = makeButton("", "#263244");
        aspectBtn.setOnClickListener(v -> cycleAspectMode());
        perfRow.addView(aspectBtn);

        importSaveBtn = makeButton(getString(R.string.btn_import_save), "#2B2936");
        importSaveBtn.setOnClickListener(v -> {
            Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            i.addCategory(Intent.CATEGORY_OPENABLE);
            i.setType("*/*");
            startActivityForResult(i, REQ_IMPORT_SAVE);
        });
        perfRow.addView(importSaveBtn);

        exportSaveBtn = makeButton(getString(R.string.btn_export_saves), "#2B2936");
        exportSaveBtn.setOnClickListener(v -> {
            Intent i = new Intent(Intent.ACTION_CREATE_DOCUMENT);
            i.addCategory(Intent.CATEGORY_OPENABLE);
            i.setType("application/zip");
            i.putExtra(Intent.EXTRA_TITLE, "bg3-saves.zip");
            startActivityForResult(i, REQ_EXPORT_SAVE);
        });
        perfRow.addView(exportSaveBtn);

        /* Dedicated diagnostics row so Copy Log and Export Log (GitHub) are always visible on phone screens. */
        android.widget.HorizontalScrollView logScroll = new android.widget.HorizontalScrollView(this);
        logScroll.setHorizontalScrollBarEnabled(false);
        LinearLayout logRow = new LinearLayout(this);
        logRow.setOrientation(LinearLayout.HORIZONTAL);
        logRow.setGravity(Gravity.CENTER_VERTICAL);
        logRow.setPadding(0, 8, 0, 4);
        logScroll.addView(logRow);
        root.addView(logScroll);

        copyLogBtn = makeButton(getString(R.string.btn_copy_log), "#2B2936");
        copyLogBtn.setOnClickListener(v -> copyDiagnosticLog());
        logRow.addView(copyLogBtn);

        exportLogBtn = makeButton(getString(R.string.btn_export_log), "#2B2936");
        exportLogBtn.setOnClickListener(v -> exportDiagnosticLog());
        logRow.addView(exportLogBtn);

        updateDriverControls();
        updateSwapRbButton();
        updatePresetButton();
        updateAspectButton();

        helpView = new TextView(this);
        helpView.setTextColor(Color.parseColor("#9A938A"));
        helpView.setTextSize(13);
        helpView.setPadding(0, 18, 0, 0);
        helpView.setText(getString(R.string.help_text,
                gameDir(this).getAbsolutePath(),
                obbDir(this).getAbsolutePath(),
                userDir(this).getAbsolutePath()));
        root.addView(helpView);

        setContentView(scroll);
        refreshState();
        checkAutoObbUnpack();
    }

    private Button makeButton(String text, String hexBg) {
        Button b = new Button(this);
        b.setText(text);
        b.setTextColor(Color.WHITE);
        b.setBackgroundColor(Color.parseColor(hexBg));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        lp.setMargins(0, 0, 16, 0);
        b.setLayoutParams(lp);
        b.setPadding(28, 16, 28, 16);
        return b;
    }

    private void updateDriverControls() {
        if (driverBtn == null || customDrivers == null) return;
        String mode = customDrivers.getMode();
        String modeLabel;
        if ("system".equals(mode)) {
            modeLabel = getString(R.string.drv_mode_system);
        } else if ("turnip".equals(mode) && customDrivers.hasBundledTurnip()) {
            modeLabel = getString(R.string.drv_mode_turnip);
        } else if ("custom".equals(mode)) {
            modeLabel = customDrivers.hasInstalled()
                    ? getString(R.string.drv_mode_custom, customDrivers.getName())
                    : getString(R.string.drv_mode_custom_none);
        } else {
            modeLabel = getString(R.string.drv_mode_auto);
        }
        driverBtn.setText(getString(R.string.btn_vulkan_driver, modeLabel));
        if (removeDrvBtn != null) {
            boolean has = customDrivers.hasInstalled();
            removeDrvBtn.setVisibility(has ? View.VISIBLE : View.GONE);
            if (has) removeDrvBtn.setText(getString(R.string.btn_remove_driver, customDrivers.getName()));
        }
    }

    private void updateSwapRbButton() {
        if (swapRbBtn == null) return;
        boolean on = getSharedPreferences(PREFS, MODE_PRIVATE).getBoolean(PREF_SWAP_RB, false);
        String state = getString(on ? R.string.state_on : R.string.state_off);
        swapRbBtn.setText(getString(R.string.btn_swap_rb, state));
        swapRbBtn.setBackgroundColor(Color.parseColor(on ? "#263B52" : "#2B2936"));
    }

    private void toggleSwapRb() {
        SharedPreferences prefs = getSharedPreferences(PREFS, MODE_PRIVATE);
        boolean next = !prefs.getBoolean(PREF_SWAP_RB, false);
        prefs.edit().putBoolean(PREF_SWAP_RB, next).apply();
        updateSwapRbButton();
    }

    private void updatePresetButton() {
        if (presetBtn == null) return;
        int p = getSharedPreferences(PREFS, MODE_PRIVATE).getInt(PREF_PERF_PRESET, SaveManager.PRESET_PERF_60);
        String label;
        if (p == SaveManager.PRESET_NATIVE_NO_FSR) label = getString(R.string.preset_native_no_fsr);
        else if (p == SaveManager.PRESET_BALANCED) label = getString(R.string.preset_balanced);
        else if (p == SaveManager.PRESET_CUSTOM) label = getString(R.string.preset_custom);
        else label = getString(R.string.preset_perf_60);
        presetBtn.setText(getString(R.string.btn_perf_preset, label));
    }

    private void updateAspectButton() {
        if (aspectBtn == null) return;
        int a = getSharedPreferences(PREFS, MODE_PRIVATE).getInt(PREF_ASPECT_MODE, 0);
        String label;
        if (a == 1) label = getString(R.string.aspect_stretch);
        else if (a == 2) label = getString(R.string.aspect_fit);
        else label = getString(R.string.aspect_native);
        aspectBtn.setText(getString(R.string.btn_aspect_mode, label));
    }

    private void cycleAspectMode() {
        SharedPreferences prefs = getSharedPreferences(PREFS, MODE_PRIVATE);
        int cur = prefs.getInt(PREF_ASPECT_MODE, 0);
        prefs.edit().putInt(PREF_ASPECT_MODE, (cur + 1) % 3).apply();
        updateAspectButton();
    }

    private void cyclePerfPreset() {
        SharedPreferences prefs = getSharedPreferences(PREFS, MODE_PRIVATE);
        int cur = prefs.getInt(PREF_PERF_PRESET, SaveManager.PRESET_PERF_60);
        int[] order = {
                SaveManager.PRESET_PERF_60,
                SaveManager.PRESET_NATIVE_NO_FSR,
                SaveManager.PRESET_BALANCED,
                SaveManager.PRESET_CUSTOM
        };
        int idx = 0;
        for (int i = 0; i < order.length; i++) if (order[i] == cur) idx = i;
        int next = order[(idx + 1) % order.length];
        prefs.edit().putInt(PREF_PERF_PRESET, next).apply();
        updatePresetButton();
    }

    private void cycleDriverMode() {
        String[] modes = customDrivers.hasBundledTurnip()
                ? new String[] { "auto", "turnip", "system", "custom" }
                : new String[] { "auto", "system", "custom" };
        String cur = customDrivers.getMode();
        int idx = 0;
        for (int i = 0; i < modes.length; i++) if (modes[i].equals(cur)) idx = i;
        customDrivers.setMode(modes[(idx + 1) % modes.length]);
        updateDriverControls();
    }

    private void pickCustomDriver() {
        Intent i = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        i.setType("*/*");
        try {
            startActivityForResult(i, REQ_DRIVER);
        } catch (Exception e) {
            statusView.setText(getString(R.string.drv_err_read, String.valueOf(e.getMessage())));
        }
    }

    private String buildDiagnosticHeader() {
        String abi = android.os.Build.SUPPORTED_ABIS.length > 0 ? android.os.Build.SUPPORTED_ABIS[0] : "?";
        String customInfo = customDrivers.hasInstalled()
                ? (customDrivers.getName() + " (" + customDrivers.getPath() + ")")
                : "none";
        String lastNative = readSmallFile(new File(userDir(this), "vk_driver_last.txt"), "(not started yet)").trim();
        String crash = readSmallFile(new File(userDir(this), "last_crash.log"), "").trim();
        SharedPreferences prefs = getSharedPreferences(PREFS, MODE_PRIVATE);
        int resMode = prefs.getInt(PREF_RES_MODE, 0);
        String resStr = resMode == 2 ? "1080p" : (resMode == 1 ? "900p" : "720p");
        int aspectMode = prefs.getInt(PREF_ASPECT_MODE, 0);
        String aspectStr = aspectMode == 1 ? "16:9 Stretch" : (aspectMode == 2 ? "16:9 Fit" : "Native Screen");
        int preset = prefs.getInt(PREF_PERF_PRESET, SaveManager.PRESET_PERF_60);
        String presetStr = preset == SaveManager.PRESET_NATIVE_NO_FSR ? "Native (No FSR)"
                : (preset == SaveManager.PRESET_BALANCED ? "Balanced"
                : (preset == SaveManager.PRESET_CUSTOM ? "Custom" : "60 FPS Perf"));
        StringBuilder sb = new StringBuilder();
        sb.append("=== BG3 Android Diagnostics ===\n");
        sb.append("App: ").append(BuildConfig.VERSION_NAME)
                .append(" (versionCode=").append(BuildConfig.VERSION_CODE)
                .append(", mode=").append(BuildConfig.LAZY_JIT ? "Lazy JIT" : "AOT + Lazy JIT").append(")\n");
        sb.append("Device: ").append(android.os.Build.MANUFACTURER).append(' ').append(android.os.Build.MODEL)
                .append(" (Android ").append(android.os.Build.VERSION.RELEASE)
                .append(", SDK ").append(android.os.Build.VERSION.SDK_INT)
                .append(", ABI ").append(abi).append(")\n");
        boolean swapRb = prefs.getBoolean(PREF_SWAP_RB, false);
        sb.append("Settings: res=").append(resStr).append(" | aspect=").append(aspectStr)
                .append(" | preset=").append(presetStr)
                .append(" | swap_rb=").append(swapRb ? "on" : "off").append('\n');
        sb.append("Vulkan Driver Config: ").append(customDrivers.getMode()).append(" | Custom: ").append(customInfo).append('\n');
        sb.append("Vulkan Driver Last Active: ").append(lastNative).append('\n');
        if (!crash.isEmpty()) sb.append("Last Crash: ").append(crash).append('\n');
        sb.append("===============================\n");
        return sb.toString();
    }

    private void copyDiagnosticLog() {
        String header = buildDiagnosticHeader();
        String body = LogExporter.readFilteredTail(new File(userDir(this), "runtime.log"), 100);
        android.content.ClipboardManager cm = (android.content.ClipboardManager) getSystemService(CLIPBOARD_SERVICE);
        if (cm != null) {
            cm.setPrimaryClip(android.content.ClipData.newPlainText("BG3 Android log", header + body));
        }
        statusView.setText(R.string.status_log_copied);
    }

    private void exportDiagnosticLog() {
        Intent i = LogExporter.createExportIntent("bg3");
        try {
            startActivityForResult(i, REQ_EXPORT_LOG);
        } catch (Exception e) {
            statusView.setText(getString(R.string.status_log_export_failed, String.valueOf(e.getMessage())));
        }
    }

    private static String readSmallFile(File f, String fallback) {
        if (!f.isFile()) return fallback;
        try (java.io.FileInputStream in = new java.io.FileInputStream(f)) {
            byte[] buf = new byte[(int) Math.min(f.length(), 4096L)];
            int n = in.read(buf);
            return n > 0 ? new String(buf, 0, n, java.nio.charset.StandardCharsets.UTF_8) : fallback;
        } catch (Exception e) {
            return fallback;
        }
    }

    private static String readLogTail100(File f) {
        if (!f.isFile()) return "(no log yet)\n";
        try (java.io.RandomAccessFile raf = new java.io.RandomAccessFile(f, "r")) {
            long len = raf.length();
            int cap = (int) Math.min(len, 32768L);
            raf.seek(len - cap);
            byte[] buf = new byte[cap];
            raf.readFully(buf);
            String[] lines = new String(buf, java.nio.charset.StandardCharsets.UTF_8).split("\n");
            int start = Math.max(0, lines.length - 100);
            StringBuilder sb = new StringBuilder();
            for (int i = start; i < lines.length; i++) sb.append(lines[i]).append('\n');
            return sb.toString();
        } catch (Exception e) {
            return "Log read error: " + e.getMessage() + "\n";
        }
    }

    private void refreshState() {
        updateDriverControls();
        boolean ready = hasGameData(this);
        playBtn.setEnabled(ready && !busy);
        playBtn.setAlpha(ready && !busy ? 1.0f : 0.45f);
        importFolderBtn.setEnabled(!busy);
        importPackBtn.setEnabled(!busy);
        clearCacheBtn.setEnabled(!busy);

        long cacheBytes = dirSize(jitCacheDir(this));
        String cacheStr = cacheBytes == 0
                ? getString(R.string.status_jit_cache_empty)
                : String.format(Locale.US, "%.1f MB", cacheBytes / (1024.0 * 1024.0));
        clearCacheBtn.setText(getString(R.string.btn_clear_jit_cache, cacheStr));

        if (!busy) {
            if (ready) {
                long[] sz = { 0 };
                int paks = countPaksAndSize(new File(gameDir(this), "Data"), sz);
                double gb = sz[0] / 1e9;
                String base = getString(R.string.status_data_found, paks, gb);
                statusView.setText(getString(R.string.status_ready_to_play, base));
            } else {
                statusView.setText(R.string.status_no_data);
            }
        }
    }

    private void checkAutoObbUnpack() {
        if (hasGameData(this) || busy) return;
        File od = obbDir(this);
        File[] list = od.listFiles();
        if (list == null) return;
        for (File f : list) {
            if (f.isFile() && (f.getName().endsWith(".zip") || f.getName().endsWith(".obb"))) {
                startImportZip(Uri.fromFile(f));
                break;
            }
        }
    }

    private void launchGame() {
        if (!hasGameData(this)) return;
        Intent i = new Intent(this, Bg3Activity.class);
        startActivity(i);
    }

    @Override
    protected void onActivityResult(int req, int res, Intent data) {
        super.onActivityResult(req, res, data);
        if (res != RESULT_OK || data == null || data.getData() == null) return;
        Uri uri = data.getData();
        if (req == REQ_EXPORT_LOG) {
            final String hdr = buildDiagnosticHeader();
            final File udir = userDir(this);
            statusView.setText(R.string.status_log_exporting);
            new Thread(() -> {
                try {
                    String content = LogExporter.buildFullExport(hdr, udir, "runtime.log");
                    long n = LogExporter.writeToUri(getContentResolver(), uri, content);
                    runOnUiThread(() -> statusView.setText(getString(R.string.status_log_exported, Math.max(1L, (n + 1023L) / 1024L))));
                } catch (Exception e) {
                    runOnUiThread(() -> statusView.setText(getString(R.string.status_log_export_failed, String.valueOf(e.getMessage()))));
                }
            }, "log-export").start();
            return;
        }
        if (req == REQ_DRIVER) {
            statusView.setText(R.string.drv_importing);
            new Thread(() -> {
                CustomDriverManager.Result r = customDrivers.importUri(uri);
                runOnUiThread(() -> {
                    updateDriverControls();
                    statusView.setText(r.message);
                });
            }, "drv-import").start();
            return;
        }
        if (req == REQ_IMPORT_SAVE) {
            statusView.setText(R.string.save_importing);
            new Thread(() -> {
                String msg = SaveManager.importSaveUri(this, uri);
                runOnUiThread(() -> statusView.setText(msg));
            }, "save-import").start();
            return;
        }
        if (req == REQ_EXPORT_SAVE) {
            statusView.setText(R.string.save_exporting);
            new Thread(() -> {
                String msg = SaveManager.exportSavesToUri(this, uri);
                runOnUiThread(() -> statusView.setText(msg));
            }, "save-export").start();
            return;
        }
        if (req == REQ_FOLDER) {
            startImportFolder(uri);
        } else if (req == REQ_ZIP) {
            startImportZip(uri);
        }
    }

    private void startImportFolder(Uri treeUri) {
        busy = true;
        progressBar.setVisibility(View.VISIBLE);
        progressBar.setIndeterminate(true);
        refreshState();
        new Thread(() -> {
            String msg = GameImporter.importFolder(this, treeUri, gameDir(this),
                    (text, permille) -> runOnUiThread(() -> {
                        statusView.setText(text);
                        if (permille >= 0) {
                            progressBar.setIndeterminate(false);
                            progressBar.setProgress(permille);
                        }
                    }));
            runOnUiThread(() -> {
                busy = false;
                progressBar.setVisibility(View.GONE);
                refreshState();
                if (msg != null) statusView.setText(msg);
            });
        }).start();
    }

    private void startImportZip(Uri zipUri) {
        busy = true;
        progressBar.setVisibility(View.VISIBLE);
        progressBar.setIndeterminate(true);
        refreshState();
        new Thread(() -> {
            String msg = GameImporter.importZip(this, zipUri, gameDir(this),
                    (text, permille) -> runOnUiThread(() -> {
                        statusView.setText(text);
                        if (permille >= 0) {
                            progressBar.setIndeterminate(false);
                            progressBar.setProgress(permille);
                        }
                    }));
            runOnUiThread(() -> {
                busy = false;
                progressBar.setVisibility(View.GONE);
                refreshState();
                if (msg != null) statusView.setText(msg);
            });
        }).start();
    }
}
