package org.hexels.edge;

import android.content.ContentProvider;
import android.content.ContentValues;
import android.content.Context;
import android.database.Cursor;
import android.database.MatrixCursor;
import android.net.Uri;
import android.os.ParcelFileDescriptor;
import android.provider.OpenableColumns;
import java.io.File;
import java.io.FileNotFoundException;

/** Supply the last reconstruction to WebView's file picker, read-only and
 * private to this app. No arbitrary filenames or filesystem URLs. */
public final class StereoProvider extends ContentProvider {
    static final String NAME = "Stereo.hexview";
    static Uri uri(Context context) {
        return Uri.parse("content://" + context.getPackageName() + ".stereo/" + NAME);
    }
    static File scene(Context context) { return new File(context.getNoBackupFilesDir(), NAME); }

    @Override public boolean onCreate() { return true; }

    @Override public ParcelFileDescriptor openFile(Uri uri, String mode) throws FileNotFoundException {
        if (!uri(getContext()).equals(uri) || !"r".equals(mode)) throw new FileNotFoundException();
        return ParcelFileDescriptor.open(scene(getContext()), ParcelFileDescriptor.MODE_READ_ONLY);
    }

    @Override public String getType(Uri uri) {
        return uri(getContext()).equals(uri) ? "application/octet-stream" : null;
    }

    @Override public Cursor query(Uri uri, String[] projection, String selection, String[] args, String order) {
        if (!uri(getContext()).equals(uri)) return null;
        String[] columns = projection != null ? projection :
            new String[]{OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE};
        MatrixCursor result = new MatrixCursor(columns);
        MatrixCursor.RowBuilder row = result.newRow();
        for (String key : columns) {
            if (OpenableColumns.DISPLAY_NAME.equals(key)) row.add(NAME);
            else if (OpenableColumns.SIZE.equals(key)) row.add(scene(getContext()).length());
            else row.add(null);
        }
        return result;
    }

    @Override public Uri insert(Uri uri, ContentValues values) { throw new UnsupportedOperationException(); }
    @Override public int delete(Uri uri, String where, String[] args) { throw new UnsupportedOperationException(); }
    @Override public int update(Uri uri, ContentValues values, String where, String[] args) {
        throw new UnsupportedOperationException();
    }
}
