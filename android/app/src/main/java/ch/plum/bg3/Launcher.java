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
    private static final int REQ_FOLDER = 1001;
    private static final int REQ_ZIP = 1002;

    private TextView statusView;
    private TextView helpView;
    private Button playBtn;
    private Button importFolderBtn;
    private Button importPackBtn;
    private Button clearCacheBtn;
    private ProgressBar progressBar;
    private RadioGroup resGroup;
    private volatile boolean busy = false;

    public static File gameDir(Context ctx) {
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
        sub.setText(getString(R.string.subtitle_lazy, BuildConfig.VERSION_NAME));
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

    private void refreshState() {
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
