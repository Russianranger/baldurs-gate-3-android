package ch.plum.bg3;

import android.content.ContentResolver;
import android.content.Context;
import android.content.SharedPreferences;
import android.database.Cursor;
import android.net.Uri;
import android.provider.OpenableColumns;

import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

/**
 * Imports and manages a user-supplied custom Vulkan driver (Adrenotools .zip with meta.json
 * or standalone arm64-v8a .so) in app-private storage (getFilesDir()/drivers/).
 */
final class CustomDriverManager {
    static final String PREF_DRIVER = "vk_driver";
    static final String PREF_NAME = "vk_custom_name";
    static final String PREF_LIB  = "vk_custom_lib";
    static final String PREF_DIR  = "vk_custom_dir";
    private static final long MAX_IMPORT_BYTES = 64L * 1024L * 1024L;

    static final class Result {
        final boolean ok;
        final String name;
        final String path;
        final String message;
        Result(boolean ok, String name, String path, String message) {
            this.ok = ok;
            this.name = name;
            this.path = path;
            this.message = message;
        }
    }

    private final Context ctx;
    private final SharedPreferences prefs;

    CustomDriverManager(Context ctx, SharedPreferences prefs) {
        this.ctx = ctx;
        this.prefs = prefs;
    }

    File driversDir() {
        return new File(ctx.getFilesDir(), "drivers");
    }

    boolean hasBundledTurnip() {
        String libDir = ctx.getApplicationInfo().nativeLibraryDir;
        return libDir != null && new File(libDir, "libvulkan_turnip.so").isFile();
    }

    String getMode() {
        return prefs.getString(PREF_DRIVER, "auto");
    }

    void setMode(String mode) {
        prefs.edit().putString(PREF_DRIVER, mode).apply();
    }

    boolean hasInstalled() {
        String lib = prefs.getString(PREF_LIB, "");
        String dir = prefs.getString(PREF_DIR, "");
        return !lib.isEmpty() && !dir.isEmpty() && new File(dir, lib).isFile();
    }

    String getName() {
        if (!hasInstalled()) return "";
        String n = prefs.getString(PREF_NAME, "");
        return !n.isEmpty() ? n : prefs.getString(PREF_LIB, "");
    }

    String getDir() {
        return hasInstalled() ? prefs.getString(PREF_DIR, "") : "";
    }

    String getLib() {
        return hasInstalled() ? prefs.getString(PREF_LIB, "") : "";
    }

    String getPath() {
        if (!hasInstalled()) return "";
        return new File(getDir(), getLib()).getAbsolutePath();
    }

    void remove() {
        deleteRecursive(driversDir());
        SharedPreferences.Editor ed = prefs.edit()
                .remove(PREF_NAME)
                .remove(PREF_LIB)
                .remove(PREF_DIR);
        if ("custom".equals(getMode())) {
            ed.putString(PREF_DRIVER, "auto");
        }
        ed.apply();
    }

    Result importUri(Uri uri) {
        File tmpFile = new File(ctx.getCacheDir(), "vk_driver_import.tmp");
        File stageDir = new File(ctx.getFilesDir(), "drivers_staging");
        try {
            String displayName = queryDisplayName(ctx.getContentResolver(), uri);
            if (displayName == null || displayName.trim().isEmpty()) displayName = "driver.so";
            displayName = sanitizeFileName(displayName);

            long copied = 0;
            byte[] head = new byte[4];
            int headLen = 0;
            try (InputStream in = ctx.getContentResolver().openInputStream(uri);
                 FileOutputStream out = new FileOutputStream(tmpFile)) {
                if (in == null) {
                    return new Result(false, "", "", ctx.getString(R.string.drv_err_read, "null stream"));
                }
                byte[] buf = new byte[32768];
                int n;
                while ((n = in.read(buf)) > 0) {
                    if (headLen < 4) {
                        int take = Math.min(4 - headLen, n);
                        System.arraycopy(buf, 0, head, headLen, take);
                        headLen += take;
                    }
                    copied += n;
                    if (copied > MAX_IMPORT_BYTES) {
                        return new Result(false, "", "", ctx.getString(R.string.drv_err_too_large));
                    }
                    out.write(buf, 0, n);
                }
            }
            if (headLen < 4) {
                return new Result(false, "", "", ctx.getString(R.string.drv_err_invalid));
            }

            deleteRecursive(stageDir);
            if (!stageDir.mkdirs()) {
                return new Result(false, "", "", ctx.getString(R.string.drv_err_read, "mkdir staging"));
            }

            String driverName;
            String targetRelPath;

            boolean isZip = (head[0] == 'P' && head[1] == 'K' && head[2] == 3 && head[3] == 4);
            boolean isElf = (head[0] == 0x7f && head[1] == 'E' && head[2] == 'L' && head[3] == 'F');

            if (isZip) {
                String metaName = null;
                String metaLib = null;
                List<String> extractedSos = new ArrayList<>();
                String stageCanon = stageDir.getCanonicalPath() + File.separator;

                try (ZipInputStream zis = new ZipInputStream(new FileInputStream(tmpFile))) {
                    ZipEntry e;
                    byte[] buf = new byte[32768];
                    while ((e = zis.getNextEntry()) != null) {
                        if (e.isDirectory()) continue;
                        String rawName = e.getName().replace('\\', '/');
                        while (rawName.startsWith("/")) rawName = rawName.substring(1);
                        if (rawName.isEmpty() || rawName.contains("..")) continue;
                        String base = rawName.contains("/") ? rawName.substring(rawName.lastIndexOf('/') + 1) : rawName;
                        if (base.equalsIgnoreCase("meta.json")) {
                            ByteArrayOutputStream baos = new ByteArrayOutputStream();
                            int n;
                            while ((n = zis.read(buf)) > 0 && baos.size() < 65536) baos.write(buf, 0, n);
                            try {
                                JSONObject j = new JSONObject(new String(baos.toByteArray(), StandardCharsets.UTF_8));
                                if (j.has("name")) metaName = j.optString("name", "").trim();
                                if (j.has("libraryName")) metaLib = j.optString("libraryName", "").trim();
                            } catch (Exception ignored) { }
                        } else if (base.toLowerCase(Locale.ROOT).endsWith(".so")) {
                            File outFile = new File(stageDir, rawName);
                            String outCanon = outFile.getCanonicalPath();
                            if (!outCanon.startsWith(stageCanon)) continue;
                            File parent = outFile.getParentFile();
                            if (parent != null) parent.mkdirs();
                            try (FileOutputStream fos = new FileOutputStream(outFile)) {
                                int n;
                                long entryBytes = 0;
                                while ((n = zis.read(buf)) > 0) {
                                    entryBytes += n;
                                    if (entryBytes > MAX_IMPORT_BYTES) {
                                        return new Result(false, "", "", ctx.getString(R.string.drv_err_too_large));
                                    }
                                    fos.write(buf, 0, n);
                                }
                            }
                            outFile.setReadable(true, false);
                            extractedSos.add(rawName);
                        }
                    }
                }

                if (extractedSos.isEmpty()) {
                    return new Result(false, "", "", ctx.getString(R.string.drv_err_no_so));
                }

                targetRelPath = pickTargetSo(extractedSos, metaLib);
                if (targetRelPath == null) {
                    return new Result(false, "", "", ctx.getString(R.string.drv_err_missing_lib, metaLib != null ? metaLib : "*.so"));
                }
                File targetFile = new File(stageDir, targetRelPath);
                if (!isElf64Aarch64(targetFile)) {
                    return new Result(false, "", "", ctx.getString(R.string.drv_err_not_arm64));
                }
                driverName = (metaName != null && !metaName.isEmpty()) ? metaName : stripExt(displayName);
            } else if (isElf) {
                if (!isElf64Aarch64(tmpFile)) {
                    return new Result(false, "", "", ctx.getString(R.string.drv_err_not_arm64));
                }
                String soName = displayName.toLowerCase(Locale.ROOT).endsWith(".so") ? displayName : (displayName + ".so");
                File outFile = new File(stageDir, soName);
                copyFile(tmpFile, outFile);
                outFile.setReadable(true, false);
                targetRelPath = soName;
                driverName = stripExt(soName);
            } else {
                return new Result(false, "", "", ctx.getString(R.string.drv_err_invalid));
            }

            File dstDir = driversDir();
            deleteRecursive(dstDir);
            if (!stageDir.renameTo(dstDir)) {
                copyDirRecursive(stageDir, dstDir);
                deleteRecursive(stageDir);
            }

            File finalTarget = new File(dstDir, targetRelPath);
            String finalDir = finalTarget.getParentFile() != null
                    ? finalTarget.getParentFile().getAbsolutePath()
                    : dstDir.getAbsolutePath();
            String finalLib = finalTarget.getName();

            prefs.edit()
                    .putString(PREF_NAME, driverName)
                    .putString(PREF_DIR, finalDir)
                    .putString(PREF_LIB, finalLib)
                    .putString(PREF_DRIVER, "custom")
                    .apply();

            return new Result(true, driverName, finalTarget.getAbsolutePath(),
                    ctx.getString(R.string.drv_imported, driverName));
        } catch (Exception e) {
            return new Result(false, "", "", ctx.getString(R.string.drv_err_read, String.valueOf(e.getMessage())));
        } finally {
            if (tmpFile.exists()) tmpFile.delete();
            if (stageDir.exists()) deleteRecursive(stageDir);
        }
    }

    private static String pickTargetSo(List<String> extractedSos, String metaLib) {
        if (metaLib != null && !metaLib.isEmpty()) {
            String wanted = metaLib.replace('\\', '/');
            for (String s : extractedSos) {
                if (s.equals(wanted)) return s;
            }
            String wantedBase = wanted.contains("/") ? wanted.substring(wanted.lastIndexOf('/') + 1) : wanted;
            for (String s : extractedSos) {
                String base = s.contains("/") ? s.substring(s.lastIndexOf('/') + 1) : s;
                if (base.equals(wantedBase)) return s;
            }
            return null;
        }
        for (String s : extractedSos) {
            String base = (s.contains("/") ? s.substring(s.lastIndexOf('/') + 1) : s).toLowerCase(Locale.ROOT);
            if (base.startsWith("vulkan.") || base.startsWith("libvulkan")) return s;
        }
        return extractedSos.get(0);
    }

    private static boolean isElf64Aarch64(File f) {
        byte[] hdr = new byte[20];
        try (FileInputStream fis = new FileInputStream(f)) {
            if (fis.read(hdr) < 20) return false;
        } catch (Exception e) {
            return false;
        }
        if (hdr[0] != 0x7f || hdr[1] != 'E' || hdr[2] != 'L' || hdr[3] != 'F') return false;
        if (hdr[4] != 2) return false; // ELFCLASS64
        if (hdr[5] != 1) return false; // ELFDATA2LSB
        int machine = (hdr[18] & 0xff) | ((hdr[19] & 0xff) << 8);
        return machine == 183; // EM_AARCH64
    }

    private static String queryDisplayName(ContentResolver cr, Uri uri) {
        try (Cursor c = cr.query(uri, new String[] { OpenableColumns.DISPLAY_NAME }, null, null, null)) {
            if (c != null && c.moveToFirst() && !c.isNull(0)) return c.getString(0);
        } catch (Exception ignored) { }
        String seg = uri.getLastPathSegment();
        if (seg != null && seg.contains("/")) seg = seg.substring(seg.lastIndexOf('/') + 1);
        return seg;
    }

    private static String sanitizeFileName(String s) {
        String clean = s.replace('\\', '/');
        if (clean.contains("/")) clean = clean.substring(clean.lastIndexOf('/') + 1);
        clean = clean.replaceAll("[^A-Za-z0-9._\\- ]", "_").trim();
        return clean.isEmpty() ? "custom_vulkan.so" : clean;
    }

    private static String stripExt(String s) {
        int dot = s.lastIndexOf('.');
        return dot > 0 ? s.substring(0, dot) : s;
    }

    private static void copyFile(File src, File dst) throws Exception {
        try (FileInputStream in = new FileInputStream(src); FileOutputStream out = new FileOutputStream(dst)) {
            byte[] buf = new byte[32768];
            int n;
            while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
        }
    }

    private static void copyDirRecursive(File src, File dst) throws Exception {
        if (src.isDirectory()) {
            dst.mkdirs();
            File[] children = src.listFiles();
            if (children != null) {
                for (File c : children) copyDirRecursive(c, new File(dst, c.getName()));
            }
        } else {
            copyFile(src, dst);
        }
    }

    private static void deleteRecursive(File f) {
        if (f == null || !f.exists()) return;
        if (f.isDirectory()) {
            File[] children = f.listFiles();
            if (children != null) {
                for (File c : children) deleteRecursive(c);
            }
        }
        f.delete();
    }
}
