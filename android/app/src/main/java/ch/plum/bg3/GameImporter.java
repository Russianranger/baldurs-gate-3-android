package ch.plum.bg3;

import android.content.ContentResolver;
import android.content.Context;
import android.database.Cursor;
import android.net.Uri;
import android.os.StatFs;
import android.provider.DocumentsContract;

import java.io.BufferedInputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.List;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

public class GameImporter {
    public interface ProgressCb {
        void onProgress(String message, int permille);
    }

    private static class DocFile {
        Uri uri;
        String relPath;
        long size;
    }

    public static String importFolder(Context ctx, Uri treeUri, File dstRoot, ProgressCb cb) {
        try {
            ContentResolver cr = ctx.getContentResolver();
            String rootDocId = DocumentsContract.getTreeDocumentId(treeUri);
            List<DocFile> files = new ArrayList<>();
            long totalBytes = scanTree(cr, treeUri, rootDocId, "", files);

            boolean hasBg3 = false, hasEngine = false;
            for (DocFile df : files) {
                if (df.relPath.equals("bin/bg3")) hasBg3 = true;
                if (df.relPath.equals("Data/Engine.pak")) hasEngine = true;
            }
            if (!hasBg3 || !hasEngine) {
                return ctx.getString(R.string.imp_missing_dirs);
            }

            //noinspection ResultOfMethodCallIgnored
            dstRoot.mkdirs();
            StatFs sf = new StatFs(dstRoot.getAbsolutePath());
            long avail = sf.getAvailableBytes();
            if (avail < totalBytes) {
                return ctx.getString(R.string.imp_low_space, totalBytes / 1e9, avail / 1e9);
            }

            byte[] buf = new byte[1024 * 1024];
            long copied = 0;
            int count = 0;
            for (DocFile df : files) {
                if (!df.relPath.startsWith("bin/") && !df.relPath.startsWith("Data/")) continue;
                File out = new File(dstRoot, df.relPath);
                if (out.isFile() && out.length() == df.size) {
                    copied += df.size;
                    count++;
                    continue;
                }
                File parent = out.getParentFile();
                if (parent != null) //noinspection ResultOfMethodCallIgnored
                    parent.mkdirs();
                try (InputStream in = cr.openInputStream(df.uri);
                     FileOutputStream fos = new FileOutputStream(out)) {
                    if (in == null) continue;
                    int n;
                    while ((n = in.read(buf)) > 0) {
                        fos.write(buf, 0, n);
                        copied += n;
                        int pm = totalBytes > 0 ? (int) Math.min(1000, copied * 1000L / totalBytes) : -1;
                        cb.onProgress(ctx.getString(R.string.progress_copying,
                                df.relPath, copied / 1e9, totalBytes / 1e9), pm);
                    }
                }
                count++;
            }
            return ctx.getString(R.string.imp_done, count, copied / 1e9);
        } catch (Exception e) {
            return ctx.getString(R.string.imp_failed, String.valueOf(e.getMessage()));
        }
    }

    private static long scanTree(ContentResolver cr, Uri treeUri, String docId,
                                 String prefix, List<DocFile> out) {
        long total = 0;
        Uri childrenUri = DocumentsContract.buildChildDocumentsUriUsingTree(treeUri, docId);
        String[] proj = {
                DocumentsContract.Document.COLUMN_DOCUMENT_ID,
                DocumentsContract.Document.COLUMN_DISPLAY_NAME,
                DocumentsContract.Document.COLUMN_MIME_TYPE,
                DocumentsContract.Document.COLUMN_SIZE
        };
        try (Cursor c = cr.query(childrenUri, proj, null, null, null)) {
            if (c == null) return 0;
            while (c.moveToNext()) {
                String cid = c.getString(0);
                String name = c.getString(1);
                String mime = c.getString(2);
                long sz = c.getLong(3);
                String rel = prefix.isEmpty() ? name : (prefix + "/" + name);
                if (DocumentsContract.Document.MIME_TYPE_DIR.equals(mime)) {
                    total += scanTree(cr, treeUri, cid, rel, out);
                } else {
                    DocFile df = new DocFile();
                    df.uri = DocumentsContract.buildDocumentUriUsingTree(treeUri, cid);
                    df.relPath = rel;
                    df.size = sz;
                    out.add(df);
                    total += sz;
                }
            }
        }
        return total;
    }

    public static String importZip(Context ctx, Uri zipUri, File dstRoot, ProgressCb cb) {
        try {
            InputStream raw = ctx.getContentResolver().openInputStream(zipUri);
            if (raw == null) return ctx.getString(R.string.status_pack_unreadable);
            byte[] buf = new byte[1024 * 1024];
            long written = 0;
            boolean foundBg3 = false;
            try (ZipInputStream zis = new ZipInputStream(new BufferedInputStream(raw, 256 * 1024))) {
                ZipEntry ze;
                while ((ze = zis.getNextEntry()) != null) {
                    if (ze.isDirectory()) continue;
                    String name = ze.getName().replace('\\', '/');
                    while (name.startsWith("/")) name = name.substring(1);
                    if (name.contains("..")) continue;
                    if (name.endsWith("bin/bg3")) foundBg3 = true;
                    File out = new File(dstRoot, name);
                    File parent = out.getParentFile();
                    if (parent != null) //noinspection ResultOfMethodCallIgnored
                        parent.mkdirs();
                    try (FileOutputStream fos = new FileOutputStream(out)) {
                        int n;
                        while ((n = zis.read(buf)) > 0) {
                            fos.write(buf, 0, n);
                            written += n;
                            cb.onProgress(ctx.getString(R.string.progress_extracting,
                                    name, written / 1e9, 0.0), -1);
                        }
                    }
                    zis.closeEntry();
                }
            }
            if (!foundBg3 && !new File(dstRoot, "bin/bg3").isFile()) {
                return ctx.getString(R.string.imp_pack_no_exe);
            }
            return ctx.getString(R.string.imp_pack_done, written / 1e9);
        } catch (Exception e) {
            return ctx.getString(R.string.status_pack_unreadable_err, String.valueOf(e.getMessage()));
        }
    }
}
