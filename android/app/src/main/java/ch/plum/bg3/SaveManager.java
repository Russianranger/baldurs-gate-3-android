package ch.plum.bg3;

import android.app.ActivityManager;
import android.content.Context;
import android.database.Cursor;
import android.net.Uri;
import android.provider.OpenableColumns;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;
import java.util.zip.ZipOutputStream;

public final class SaveManager {
    public static final int PRESET_PERF_60 = 0;
    public static final int PRESET_BALANCED = 1;
    public static final int PRESET_CUSTOM = 2;
    public static final int PRESET_NATIVE_NO_FSR = 3;

    private SaveManager() {}

    public static File modsDir(Context ctx) {
        return new File(Launcher.userDir(ctx), "Larian Studios/Baldur's Gate 3/Mods");
    }

    public static File publicProfileDir(Context ctx) {
        return new File(Launcher.userDir(ctx), "Larian Studios/Baldur's Gate 3/PlayerProfiles/Public");
    }

    public static File storySavesDir(Context ctx) {
        return new File(publicProfileDir(ctx), "Savegames/Story");
    }

    public static File graphicSettingsFile(Context ctx) {
        return new File(Launcher.userDir(ctx),
                "Larian Studios/Baldur's Gate 3/graphicSettings.lsx");
    }

    /**
     * Merge performance/60-FPS settings into BG3's graphicSettings.lsx while preserving
     * existing keys (calibration, custom entries). Does nothing for PRESET_CUSTOM.
     */
    public static void applyPerformancePreset(Context ctx, int preset, int maxW, int maxH) {
        if (preset == PRESET_CUSTOM) return;
        File f = graphicSettingsFile(ctx);
        File parent = f.getParentFile();
        if (parent != null && !parent.isDirectory()) {
            //noinspection ResultOfMethodCallIgnored
            parent.mkdirs();
        }
        File md = modsDir(ctx);
        if (!md.isDirectory()) {
            //noinspection ResultOfMethodCallIgnored
            md.mkdirs();
        }

        // Preserve existing entries (MapKey -> [typeAttr, valueType, value])
        LinkedHashMap<String, String[]> entries = new LinkedHashMap<>();
        if (f.isFile() && f.length() < 1024 * 1024) {
            try (FileInputStream in = new FileInputStream(f)) {
                byte[] data = in.readAllBytes();
                String xml = new String(data, StandardCharsets.UTF_8);
                Pattern nodePat = Pattern.compile(
                        "<node\\s+id=\"ConfigEntry\"[^>]*>(.*?)</node>", Pattern.DOTALL);
                Pattern attrPat = Pattern.compile(
                        "<attribute\\s+id=\"([^\"]+)\"\\s+type=\"([^\"]+)\"\\s+value=\"([^\"]*)\"\\s*/>");
                Matcher nm = nodePat.matcher(xml);
                while (nm.find()) {
                    String body = nm.group(1);
                    String mapKey = null, typeVal = "0", valType = "int32", val = "0";
                    Matcher am = attrPat.matcher(body);
                    while (am.find()) {
                        String id = am.group(1);
                        if ("MapKey".equals(id)) mapKey = am.group(3);
                        else if ("Type".equals(id)) typeVal = am.group(3);
                        else if ("Value".equals(id)) {
                            valType = am.group(2);
                            val = am.group(3);
                        }
                    }
                    if (mapKey != null && !mapKey.isEmpty()) {
                        entries.put(mapKey, new String[] { typeVal, valType, val });
                    }
                }
            } catch (Exception ignored) {}
        }

        // Baseline keys always valid for Patch 8
        putInt(entries, "GraphicSettingsVersion", 5);
        putInt(entries, "RefreshRateNumerator", 60);
        putInt(entries, "RefreshRateDenominator", 1);
        putInt(entries, "ScreenWidth", maxW);
        putInt(entries, "ScreenHeight", maxH);
        putInt(entries, "FrameCapEnabled", 0);
        putInt(entries, "FrameCapFPS", 60);
        putInt(entries, "VSync", 0);

        boolean lowRam = isLowRamDevice(ctx);

        if (preset == PRESET_PERF_60) {
            // Crisp 60-FPS handheld preset (BG3 Patch 8 uses inverted quality indices: 0=High, 2/3=Low).
            // Exact BG3 EFSR2Mode ratio table (bin/bg3): 0=Quality (1.5x / 67%), 1=Balanced (1.7x / 59%),
            // 2=Performance (2.0x / 50%), 3=Ultra Performance (3.0x / 33%), 4=Ultra Quality (1.2x / 83%).
            // Use FSR 2.2 Quality (0 = 67%, 1280x720 internal at 1080p) on >9.5 GB devices and
            // Balanced (1 = 59%) on 8 GB / 720p, paired with FSR2 RCAS UpscaleSharpness (0.65).
            putStr(entries, "CurrentSettings", "Custom");
            putInt(entries, "DynamicCrowds", 0);
            putInt(entries, "AnimationLODDetail", lowRam ? 2 : 1);
            putInt(entries, "ModelDetail", lowRam ? 2 : 1);
            putInt(entries, "DetailDistance", 2);
            putInt(entries, "InstanceDistance", 2);
            putInt(entries, "ShadowQuality", 2);
            putInt(entries, "CloudsQuality", 3);
            putInt(entries, "FogQuality", 3);
            putInt(entries, "TerrainTextureDetail", lowRam ? 2 : 1);
            putInt(entries, "TextureDetail", lowRam ? 2 : 1);
            putInt(entries, "TextureFiltering", 1);
            putInt(entries, "SSAOEnabled", 0);
            putInt(entries, "DOF", 0);
            putInt(entries, "DOFQuality", 0);
            putInt(entries, "SSSS", 0);
            putInt(entries, "BloomEnabled", 1);
            putInt(entries, "GodRaysEnabled", 0);
            putInt(entries, "AntiAliasing", 0);         // FSR 2.2 handles temporal AA
            putInt(entries, "CASEnabled", 0);
            putFloat(entries, "CASSharpness", 0.65f);
            putFloat(entries, "UpscaleSharpness", 0.65f);
            putInt(entries, "TripleBuffering", 0);
            putInt(entries, "ResolutionUpscaleType", 2); // FSR 2.2
            putInt(entries, "FSR2Mode", (!lowRam && maxW >= 1600) ? 0 : 1); // 0=Quality (67%), 1=Balanced (59%)
        } else if (preset == PRESET_NATIVE_NO_FSR) {
            // 100% Native resolution (no FSR) sharp preset: High textures + 16x AF on >9.5 GB devices,
            // TAA + FidelityFX CAS sharpening (zero jaggies, native 1x1 lighting & native dither resolve).
            putStr(entries, "CurrentSettings", "Custom");
            putInt(entries, "DynamicCrowds", 0);
            putInt(entries, "AnimationLODDetail", 1);
            putInt(entries, "ModelDetail", 1);
            putInt(entries, "DetailDistance", lowRam ? 2 : 1);
            putInt(entries, "InstanceDistance", lowRam ? 2 : 1);
            putInt(entries, "ShadowQuality", lowRam ? 2 : 1);
            putInt(entries, "CloudsQuality", 3);
            putInt(entries, "FogQuality", 3);
            putInt(entries, "TerrainTextureDetail", lowRam ? 1 : 0);
            putInt(entries, "TextureDetail", lowRam ? 1 : 0);
            putInt(entries, "TextureFiltering", lowRam ? 1 : 0);
            putInt(entries, "SSAOEnabled", 0);
            putInt(entries, "DOF", 0);
            putInt(entries, "DOFQuality", 0);
            putInt(entries, "SSSS", 0);
            putInt(entries, "BloomEnabled", 1);
            putInt(entries, "GodRaysEnabled", 0);
            putInt(entries, "AntiAliasing", 2);         // TAA (smooth edges, no pixel shimmer)
            putInt(entries, "CASEnabled", 1);
            putFloat(entries, "CASSharpness", 0.55f);
            putInt(entries, "TripleBuffering", 0);
            putInt(entries, "ResolutionUpscaleType", 0); // 100% Native resolution, no FSR upscaling
        } else if (preset == PRESET_BALANCED) {
            // High-detail balanced preset: FSR 2.2 Ultra Quality (4 = 1.2x / 83% = 1600x900 at 1080p) + RCAS.
            putStr(entries, "CurrentSettings", "Medium");
            putInt(entries, "DynamicCrowds", 0);
            putInt(entries, "AnimationLODDetail", lowRam ? 1 : 0);
            putInt(entries, "ModelDetail", lowRam ? 1 : 0);
            putInt(entries, "DetailDistance", 1);
            putInt(entries, "InstanceDistance", 1);
            putInt(entries, "ShadowQuality", 1);
            putInt(entries, "CloudsQuality", 2);
            putInt(entries, "FogQuality", 2);
            putInt(entries, "TerrainTextureDetail", lowRam ? 1 : 0);
            putInt(entries, "TextureDetail", lowRam ? 1 : 0);
            putInt(entries, "TextureFiltering", lowRam ? 1 : 0);
            putInt(entries, "SSAOEnabled", 0);
            putInt(entries, "DOF", 0);
            putInt(entries, "DOFQuality", 0);
            putInt(entries, "SSSS", 0);
            putInt(entries, "BloomEnabled", 1);
            putInt(entries, "AntiAliasing", 0);         // FSR 2.2 handles temporal AA
            putInt(entries, "CASEnabled", 0);
            putFloat(entries, "CASSharpness", 0.55f);
            putFloat(entries, "UpscaleSharpness", 0.55f);
            putInt(entries, "TripleBuffering", 0);
            putInt(entries, "ResolutionUpscaleType", 2); // FSR 2.2
            putInt(entries, "FSR2Mode", 4);              // 4=Ultra Quality (83% / 1.2x)
        }

        StringBuilder sb = new StringBuilder(4096);
        sb.append("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
        sb.append("<save>\n");
        sb.append("    <version major=\"4\" minor=\"8\" revision=\"0\" build=\"700\"/>\n");
        sb.append("    <region id=\"Config\">\n");
        sb.append("        <node id=\"root\">\n");
        sb.append("            <attribute id=\"Version64\" type=\"int64\" value=\"36169534507319298\"/>\n");
        sb.append("            <children>\n");
        for (Map.Entry<String, String[]> e : entries.entrySet()) {
            String[] v = e.getValue();
            sb.append("                <node id=\"ConfigEntry\">\n");
            sb.append("                    <attribute id=\"MapKey\" type=\"FixedString\" value=\"")
                    .append(escapeXml(e.getKey())).append("\"/>\n");
            sb.append("                    <attribute id=\"Type\" type=\"int32\" value=\"")
                    .append(escapeXml(v[0])).append("\"/>\n");
            sb.append("                    <attribute id=\"Value\" type=\"")
                    .append(escapeXml(v[1])).append("\" value=\"")
                    .append(escapeXml(v[2])).append("\"/>\n");
            sb.append("                </node>\n");
        }
        sb.append("            </children>\n");
        sb.append("        </node>\n");
        sb.append("    </region>\n");
        sb.append("</save>\n");

        File tmp = new File(f.getParentFile(), "graphicSettings.lsx.tmp");
        try (FileOutputStream out = new FileOutputStream(tmp)) {
            out.write(sb.toString().getBytes(StandardCharsets.UTF_8));
            out.flush();
            //noinspection ResultOfMethodCallIgnored
            tmp.renameTo(f);
        } catch (Exception ignored) {
            //noinspection ResultOfMethodCallIgnored
            tmp.delete();
        }
    }

    private static boolean isLowRamDevice(Context ctx) {
        try {
            ActivityManager am = (ActivityManager) ctx.getSystemService(Context.ACTIVITY_SERVICE);
            if (am != null) {
                ActivityManager.MemoryInfo mi = new ActivityManager.MemoryInfo();
                am.getMemoryInfo(mi);
                return mi.totalMem > 0 && mi.totalMem <= (9500L * 1024L * 1024L);
            }
        } catch (Throwable ignored) {}
        return false;
    }

    private static void putInt(Map<String, String[]> map, String key, int value) {
        map.put(key, new String[] { "0", "int32", String.valueOf(value) });
    }

    private static void putStr(Map<String, String[]> map, String key, String value) {
        map.put(key, new String[] { "1", "LSString", value });
    }

    private static void putFloat(Map<String, String[]> map, String key, float value) {
        map.put(key, new String[] { "2", "float", String.format(java.util.Locale.US, "%.4f", value) });
    }

    private static String escapeXml(String s) {
        return s.replace("&", "&amp;").replace("\"", "&quot;")
                .replace("<", "&lt;").replace(">", "&gt;");
    }

    private static String queryDisplayName(Context ctx, Uri uri) {
        try (Cursor c = ctx.getContentResolver().query(uri, null, null, null, null)) {
            if (c != null && c.moveToFirst()) {
                int idx = c.getColumnIndex(OpenableColumns.DISPLAY_NAME);
                if (idx >= 0) {
                    String n = c.getString(idx);
                    if (n != null && !n.trim().isEmpty()) return n.trim();
                }
            }
        } catch (Exception ignored) {}
        String last = uri.getLastPathSegment();
        return last != null ? last : "ImportedSave.lsv";
    }

    private static String sanitizeName(String raw) {
        String s = raw.replace('\\', '/');
        int slash = s.lastIndexOf('/');
        if (slash >= 0) s = s.substring(slash + 1);
        s = s.replace("..", "_").trim();
        return s.isEmpty() ? "ImportedSave" : s;
    }

    /**
     * Import a .lsv save file or a .zip archive containing one or more BG3 save folders.
     */
    public static String importSaveUri(Context ctx, Uri uri) {
        File storyDir = storySavesDir(ctx);
        if (!storyDir.isDirectory() && !storyDir.mkdirs()) {
            return ctx.getString(R.string.save_err_io, storyDir.getAbsolutePath());
        }
        String name = sanitizeName(queryDisplayName(ctx, uri));
        String lower = name.toLowerCase(java.util.Locale.US);
        try {
            if (lower.endsWith(".lsv")) {
                String stem = name.substring(0, name.length() - 4);
                File slotDir = new File(storyDir, stem);
                if (!slotDir.isDirectory() && !slotDir.mkdirs()) {
                    return ctx.getString(R.string.save_err_io, slotDir.getAbsolutePath());
                }
                File out = new File(slotDir, name);
                try (InputStream in = ctx.getContentResolver().openInputStream(uri);
                     OutputStream os = new BufferedOutputStream(new FileOutputStream(out))) {
                    if (in == null) return ctx.getString(R.string.save_err_io, name);
                    copyStream(in, os);
                }
                return ctx.getString(R.string.save_imported, 1);
            } else if (lower.endsWith(".pak")) {
                File md = modsDir(ctx);
                if (!md.isDirectory() && !md.mkdirs()) {
                    return ctx.getString(R.string.save_err_io, md.getAbsolutePath());
                }
                File out = new File(md, name);
                try (InputStream in = ctx.getContentResolver().openInputStream(uri);
                     OutputStream os = new BufferedOutputStream(new FileOutputStream(out))) {
                    if (in == null) return ctx.getString(R.string.save_err_io, name);
                    copyStream(in, os);
                }
                return ctx.getString(R.string.save_imported, 1);
            } else if (lower.endsWith(".zip")) {
                int importedCount = 0;
                File md = modsDir(ctx);
                File profDir = publicProfileDir(ctx);
                String baseCanon = storyDir.getCanonicalPath() + File.separator;
                try (InputStream raw = ctx.getContentResolver().openInputStream(uri);
                     ZipInputStream zin = new ZipInputStream(new BufferedInputStream(raw))) {
                    ZipEntry ze;
                    while ((ze = zin.getNextEntry()) != null) {
                        if (ze.isDirectory()) { zin.closeEntry(); continue; }
                        String en = ze.getName().replace('\\', '/');
                        while (en.startsWith("/")) en = en.substring(1);
                        if (en.isEmpty() || en.contains("..")) { zin.closeEntry(); continue; }
                        String lowEn = en.toLowerCase(java.util.Locale.US);
                        if (lowEn.endsWith(".pak")) {
                            if (!md.isDirectory()) {
                                //noinspection ResultOfMethodCallIgnored
                                md.mkdirs();
                            }
                            File dst = new File(md, sanitizeName(en));
                            try (OutputStream os = new BufferedOutputStream(new FileOutputStream(dst))) {
                                copyStream(zin, os);
                            }
                            importedCount++;
                            zin.closeEntry();
                            continue;
                        }
                        if (lowEn.equals("modsettings.lsx") || lowEn.endsWith("/modsettings.lsx")) {
                            if (!profDir.isDirectory()) {
                                //noinspection ResultOfMethodCallIgnored
                                profDir.mkdirs();
                            }
                            File dst = new File(profDir, "modsettings.lsx");
                            try (OutputStream os = new BufferedOutputStream(new FileOutputStream(dst))) {
                                copyStream(zin, os);
                            }
                            importedCount++;
                            zin.closeEntry();
                            continue;
                        }
                        // Strip leading Story/ or Savegames/Story/ prefix if present
                        int storyIdx = lowEn.lastIndexOf("story/");
                        if (storyIdx >= 0) {
                            en = en.substring(storyIdx + 6);
                            lowEn = en.toLowerCase(java.util.Locale.US);
                        }
                        if (!lowEn.endsWith(".lsv") && !lowEn.endsWith(".webp") && !lowEn.endsWith(".png")) {
                            zin.closeEntry();
                            continue;
                        }
                        // Ensure every .lsv sits inside a save subfolder
                        if (!en.contains("/") && lowEn.endsWith(".lsv")) {
                            String stem = en.substring(0, en.length() - 4);
                            en = stem + "/" + en;
                        }
                        File dst = new File(storyDir, en);
                        if (!dst.getCanonicalPath().startsWith(baseCanon)) {
                            zin.closeEntry();
                            continue;
                        }
                        File dp = dst.getParentFile();
                        if (dp != null && !dp.isDirectory()) {
                            //noinspection ResultOfMethodCallIgnored
                            dp.mkdirs();
                        }
                        try (OutputStream os = new BufferedOutputStream(new FileOutputStream(dst))) {
                            copyStream(zin, os);
                        }
                        if (lowEn.endsWith(".lsv")) importedCount++;
                        zin.closeEntry();
                    }
                }
                if (importedCount == 0) return ctx.getString(R.string.save_err_none_in_zip);
                return ctx.getString(R.string.save_imported, importedCount);
            }
            return ctx.getString(R.string.save_err_invalid);
        } catch (Exception e) {
            return ctx.getString(R.string.save_err_io, String.valueOf(e.getMessage()));
        }
    }

    /**
     * Export all saves in Savegames/Story/ to a user-selected ZIP URI via SAF.
     */
    public static String exportSavesToUri(Context ctx, Uri uri) {
        File storyDir = storySavesDir(ctx);
        if (!storyDir.isDirectory()) {
            return ctx.getString(R.string.save_export_empty);
        }
        int[] count = { 0 };
        try (OutputStream raw = ctx.getContentResolver().openOutputStream(uri);
             ZipOutputStream zos = new ZipOutputStream(new BufferedOutputStream(raw))) {
            zipDir(storyDir, "", zos, count);
            zos.finish();
            if (count[0] == 0) return ctx.getString(R.string.save_export_empty);
            return ctx.getString(R.string.save_exported, count[0]);
        } catch (Exception e) {
            return ctx.getString(R.string.save_err_io, String.valueOf(e.getMessage()));
        }
    }

    private static void zipDir(File dir, String prefix, ZipOutputStream zos, int[] fileCount) throws Exception {
        File[] list = dir.listFiles();
        if (list == null) return;
        for (File f : list) {
            String rel = prefix.isEmpty() ? f.getName() : (prefix + "/" + f.getName());
            if (f.isDirectory()) {
                zipDir(f, rel, zos, fileCount);
            } else if (f.isFile()) {
                zos.putNextEntry(new ZipEntry(rel));
                try (InputStream in = new BufferedInputStream(new FileInputStream(f))) {
                    copyStream(in, zos);
                }
                zos.closeEntry();
                fileCount[0]++;
            }
        }
    }

    private static void copyStream(InputStream in, OutputStream out) throws Exception {
        byte[] buf = new byte[65536];
        int n;
        while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
    }
}
