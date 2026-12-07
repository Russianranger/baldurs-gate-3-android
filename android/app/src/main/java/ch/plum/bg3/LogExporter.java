package ch.plum.bg3;

import android.content.ContentResolver;
import android.content.Intent;
import android.net.Uri;

import java.io.BufferedReader;
import java.io.File;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.io.RandomAccessFile;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.TimeUnit;

/**
 * SAF log exporter for GitHub issue reports (zero storage permissions, no ADB).
 * Produces a single UTF-8 report containing the diagnostic header, full filtered runtime log
 * (with shutdown teardown spam collapsed), crash/stopdump/stderr logs, and recent logcat.
 */
final class LogExporter {
    private static final int EXPORT_MAIN_MAX_BYTES = 2 * 1024 * 1024;
    private static final int EXPORT_AUX_MAX_BYTES = 256 * 1024;
    private static final int COPY_TAIL_MAX_BYTES = 256 * 1024;

    private LogExporter() { }

    static Intent createExportIntent(String filePrefix) {
        String ts = new SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(new Date());
        Intent i = new Intent(Intent.ACTION_CREATE_DOCUMENT);
        i.addCategory(Intent.CATEGORY_OPENABLE);
        i.setType("text/plain");
        i.putExtra(Intent.EXTRA_TITLE, filePrefix + "-log-" + ts + ".txt");
        return i;
    }

    static String readFilteredTail(File f, int maxLines) {
        if (f == null || !f.isFile()) return "(no log yet)\n";
        String raw = readTailBytes(f, COPY_TAIL_MAX_BYTES);
        String filtered = collapseTeardownSpam(raw);
        String[] lines = filtered.split("\n");
        int start = Math.max(0, lines.length - maxLines);
        StringBuilder sb = new StringBuilder();
        for (int i = start; i < lines.length; i++) sb.append(lines[i]).append('\n');
        return sb.toString();
    }

    static String buildFullExport(String header, File userDir, String primaryLogName) {
        StringBuilder sb = new StringBuilder(64 * 1024);
        sb.append(header);
        if (!header.endsWith("\n")) sb.append('\n');

        File primary = new File(userDir, primaryLogName);
        sb.append("\n=== Runtime Log (").append(primaryLogName).append(") ===\n");
        if (primary.isFile() && primary.length() > 0) {
            if (primary.length() > EXPORT_MAIN_MAX_BYTES) {
                sb.append("[truncated to last ").append(EXPORT_MAIN_MAX_BYTES / 1024)
                  .append(" KiB of ").append(primary.length() / 1024).append(" KiB]\n");
            }
            sb.append(collapseTeardownSpam(readTailBytes(primary, EXPORT_MAIN_MAX_BYTES)));
        } else {
            sb.append("(no runtime log yet)\n");
        }

        File stderr = new File(userDir, "stderr.log");
        if (stderr.isFile() && stderr.length() > 0) {
            sb.append("\n=== Stderr Log (stderr.log) ===\n");
            sb.append(collapseTeardownSpam(readTailBytes(stderr, EXPORT_AUX_MAX_BYTES)));
        }

        for (File aux : findAuxDiagFiles(userDir, primaryLogName)) {
            sb.append("\n=== Diagnostic File (").append(aux.getName()).append(") ===\n");
            sb.append(collapseTeardownSpam(readTailBytes(aux, 128 * 1024)));
        }

        String lc = captureRecentLogcat(200);
        if (lc != null && !lc.isEmpty()) {
            sb.append("\n=== Recent Logcat (last 200 lines) ===\n");
            sb.append(lc);
        }
        return sb.toString();
    }

    static long writeToUri(ContentResolver cr, Uri dst, String content) throws IOException {
        byte[] bytes = content.getBytes(StandardCharsets.UTF_8);
        OutputStream os = null;
        try {
            try { os = cr.openOutputStream(dst, "wt"); } catch (Exception ignored) { }
            if (os == null) os = cr.openOutputStream(dst);
            if (os == null) throw new IOException("Could not open destination document");
            os.write(bytes);
            os.flush();
            return bytes.length;
        } finally {
            if (os != null) try { os.close(); } catch (IOException ignored) { }
        }
    }

    private static List<File> findAuxDiagFiles(File userDir, String primaryLogName) {
        List<File> out = new ArrayList<>();
        if (userDir == null || !userDir.isDirectory()) return out;
        File[] files = userDir.listFiles();
        if (files == null) return out;
        Arrays.sort(files, (a, b) -> Long.compare(b.lastModified(), a.lastModified()));
        for (File f : files) {
            if (!f.isFile() || f.length() == 0) continue;
            String n = f.getName();
            if (n.equals(primaryLogName) || n.equals("stderr.log")) continue;
            String nl = n.toLowerCase(Locale.ROOT);
            boolean match = nl.equals("last_crash.log")
                    || nl.startsWith("stopdump-")
                    || nl.equals("port-last-trap.txt")
                    || nl.startsWith("crash")
                    || (nl.endsWith(".log") && (nl.contains("driver") || nl.contains("trap") || nl.contains("vk")));
            if (match) {
                out.add(f);
                if (out.size() >= 4) break;
            }
        }
        return out;
    }

    private static String readTailBytes(File f, int maxBytes) {
        try (RandomAccessFile raf = new RandomAccessFile(f, "r")) {
            long len = raf.length();
            int cap = (int) Math.min(len, (long) maxBytes);
            raf.seek(len - cap);
            byte[] buf = new byte[cap];
            raf.readFully(buf);
            String s = new String(buf, StandardCharsets.UTF_8);
            if (len > cap) {
                int nl = s.indexOf('\n');
                if (nl >= 0 && nl + 1 < s.length()) s = s.substring(nl + 1);
            }
            return s.endsWith("\n") ? s : s + "\n";
        } catch (Exception e) {
            return "(read error: " + e.getMessage() + ")\n";
        }
    }

    static String collapseTeardownSpam(String raw) {
        if (raw == null || raw.isEmpty()) return "";
        String[] lines = raw.split("\n");
        StringBuilder sb = new StringBuilder(raw.length());
        int spamRun = 0;
        for (String line : lines) {
            if (isTeardownSpamLine(line)) {
                spamRun++;
                if (spamRun <= 2) sb.append(line).append('\n');
            } else {
                if (spamRun > 2) {
                    sb.append("... [").append(spamRun - 2).append(" repeated teardown lines omitted] ...\n");
                }
                spamRun = 0;
                sb.append(line).append('\n');
            }
        }
        if (spamRun > 2) {
            sb.append("... [").append(spamRun - 2).append(" repeated teardown lines omitted] ...\n");
        }
        return sb.toString();
    }

    private static boolean isTeardownSpamLine(String line) {
        return line.contains("VirtualFree")
                || line.contains("DeleteCriticalSection")
                || line.contains("HeapFree")
                || line.contains("CloseHandle(")
                || line.contains("munmap(");
    }

    private static String captureRecentLogcat(int maxLines) {
        Process p = null;
        try {
            p = new ProcessBuilder("logcat", "-d", "-t", String.valueOf(maxLines), "-v", "threadtime")
                    .redirectErrorStream(true)
                    .start();
            StringBuilder sb = new StringBuilder();
            try (BufferedReader br = new BufferedReader(new InputStreamReader(p.getInputStream(), StandardCharsets.UTF_8))) {
                String line;
                while ((line = br.readLine()) != null) {
                    sb.append(line).append('\n');
                    if (sb.length() > 64 * 1024) break;
                }
            }
            p.waitFor(2, TimeUnit.SECONDS);
            return sb.toString();
        } catch (Throwable ignored) {
            return "";
        } finally {
            if (p != null) p.destroy();
        }
    }
}
