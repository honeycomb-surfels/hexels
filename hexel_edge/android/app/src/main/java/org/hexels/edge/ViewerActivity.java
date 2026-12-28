package org.hexels.edge;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.ActivityNotFoundException;
import android.content.Intent;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Toast;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.concurrent.CancellationException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

/** Local viewer and stereo capture. The WebView gets only explicitly selected files. */
public final class ViewerActivity extends Activity {
    private static final String ORIGIN = "https://appassets.androidplatform.net/";
    private static final int PICK_SCENE = 1, LEFT = 2, RIGHT = 3, SAVE = 4;
    private WebView viewer;
    private ValueCallback<Uri[]> pending;
    private Uri left;
    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private AlertDialog dialog;
    private Future<?> job;

    @Override protected void onCreate(Bundle state) {
        super.onCreate(state);
        viewer = new WebView(this);
        viewer.setBackgroundColor(0xff111314);
        viewer.setFitsSystemWindows(true);
        WebSettings settings = viewer.getSettings();
        settings.setJavaScriptEnabled(true);
        settings.setAllowFileAccess(false);
        settings.setAllowContentAccess(false);
        settings.setBlockNetworkLoads(true);
        viewer.setWebViewClient(new WebViewClient() {
            @Override public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
                return true;
            }

            @Override public WebResourceResponse shouldInterceptRequest(WebView view, WebResourceRequest request) {
                String name = request.getUrl().getLastPathSegment();
                if (name != null && (ORIGIN + name).equals(request.getUrl().toString())) {
                    String mime;
                    switch (name) {
                        case "index.html": mime = "text/html"; break;
                        case "style.css": mime = "text/css"; break;
                        case "scene.js":
                        case "renderer.js":
                        case "viewer.js": mime = "application/javascript"; break;
                        default: return missing();
                    }
                    try {
                        return new WebResourceResponse(mime, "UTF-8", getAssets().open(name));
                    } catch (IOException ignored) { /* Reject missing assets. */ }
                }
                return missing();
            }

            private WebResourceResponse missing() {
                return new WebResourceResponse("text/plain", "UTF-8", 404, "Missing asset", null, null);
            }
        });
        viewer.setWebChromeClient(new WebChromeClient() {
            @Override public boolean onShowFileChooser(WebView view, ValueCallback<Uri[]> result,
                                                       FileChooserParams params) {
                if (pending != null || job != null) {
                    result.onReceiveValue(null);
                    return true;
                }
                pending = result;
                scenes();
                return true;
            }
        });
        setContentView(viewer);
        viewer.loadUrl(ORIGIN + "index.html");
    }

    private void complete(Uri uri) {
        ValueCallback<Uri[]> callback = pending;
        pending = null;
        left = null;
        if (callback != null) callback.onReceiveValue(uri == null ? null : new Uri[]{uri});
    }

    private AlertDialog.Builder prompt(String title) {
        return new AlertDialog.Builder(this).setTitle(title)
            .setOnCancelListener(d -> complete(null))
            .setNegativeButton("Cancel", (d, which) -> complete(null));
    }

    private void scenes() {
        if (Build.VERSION.SDK_INT < 28) { pick(PICK_SCENE); return; }
        boolean recent = StereoProvider.scene(this).isFile();
        String[] choices = recent
            ? new String[]{"Open a .hexview file", "Build from two photos", "Reopen last stereo scene",
                           "Save stereo scene to Files", "Delete stereo scene"}
            : new String[]{"Open a .hexview file", "Build from two photos"};
        dialog = prompt("Scenes").setItems(choices, (d, index) -> {
            switch (index) {
                case 0: pick(PICK_SCENE); break;
                case 1:
                    dialog = prompt("Stereo pair · 1 of 2")
                        .setMessage("Choose the left photo first. For the second, slide your phone a few "
                            + "centimetres to the right without turning it. Keep a still, detailed subject "
                            + "in both frames. Use the same zoom and keep the phone level.\n\n"
                            + "This estimates relative depth. Missing matches leave gaps."
                            + (recent ? " A successful build replaces your last stereo scene." : ""))
                        .setPositiveButton("Pick left photo", (p, which) -> pick(LEFT)).show();
                    break;
                case 2: complete(StereoProvider.uri(this)); break;
                case 3: pick(SAVE); break;
                case 4:
                    dialog = prompt("Delete saved stereo scene?")
                        .setMessage("Removes the app’s copy. Original photos and exported files are kept.")
                        .setPositiveButton("Delete", (p, which) -> {
                            complete(null);
                            if (StereoProvider.scene(this).delete()) viewer.reload();
                            else message("Could not remove the saved scene.");
                        }).show();
                    break;
                default: complete(null);
            }
        }).show();
    }

    private void pick(int request) {
        Intent pick = new Intent(request == SAVE ? Intent.ACTION_CREATE_DOCUMENT : Intent.ACTION_OPEN_DOCUMENT)
            .addCategory(Intent.CATEGORY_OPENABLE).putExtra(Intent.EXTRA_LOCAL_ONLY, true);
        if (request == SAVE) pick.setType("application/octet-stream").putExtra(Intent.EXTRA_TITLE, StereoProvider.NAME);
        else pick.setType(request == PICK_SCENE ? "*/*" : "image/*");
        try {
            startActivityForResult(pick, request);
        } catch (ActivityNotFoundException missingPicker) {
            complete(null);
            message("Enable the system Files app to choose a file.");
        }
    }

    private void message(String text) { Toast.makeText(this, text, Toast.LENGTH_LONG).show(); }

    @Override protected void onActivityResult(int request, int result, Intent data) {
        super.onActivityResult(request, result, data);
        if (pending == null) return;
        Uri uri = result == RESULT_OK && data != null ? data.getData() : null;
        if (uri == null || !"content".equals(uri.getScheme())) { complete(null); return; }
        if (request == PICK_SCENE) { complete(uri); return; }
        if (request == SAVE) { process(null, uri); return; }
        if (request == LEFT) {
            left = uri;
            dialog = prompt("Stereo pair · 2 of 2")
                .setMessage("Pick the second photo taken from the right. Both photos stay on this device.")
                .setPositiveButton("Pick right photo", (p, which) -> pick(RIGHT)).show();
        } else if (request == RIGHT && left != null) {
            if (left.equals(uri)) {
                complete(null);
                message("Pick two different photos, starting with the left view.");
            } else process(left, uri);
        } else complete(null);
    }

    private void process(Uri first, Uri selected) {
        boolean saving = first == null;
        dialog = new AlertDialog.Builder(this).setCancelable(false)
            .setMessage(saving ? "Saving stereo scene…" : "Matching details and building Hexels…").show();
        job = worker.submit(() -> {
            String error = null;
            try {
                File scene = StereoProvider.scene(this);
                if (saving) {
                    try (FileInputStream input = new FileInputStream(scene);
                         OutputStream output = getContentResolver().openOutputStream(selected, "wt")) {
                        if (output == null) throw new IOException();
                        byte[] chunk = new byte[64 * 1024];
                        for (int n; (n = input.read(chunk)) != -1;) output.write(chunk, 0, n);
                    }
                } else if (Build.VERSION.SDK_INT >= 28) {
                    byte[] data = StereoDecoder.build(getContentResolver(), first, selected);
                    File temp = File.createTempFile("stereo", ".tmp", getCacheDir());
                    try {
                        Files.write(temp.toPath(), data);
                        if (Thread.currentThread().isInterrupted()) return;
                        Files.move(temp.toPath(), scene.toPath(), StandardCopyOption.ATOMIC_MOVE,
                                   StandardCopyOption.REPLACE_EXISTING);
                    } finally { temp.delete(); }
                }
            } catch (CancellationException cancelled) {
                return;
            } catch (IllegalArgumentException invalid) {
                error = invalid.getMessage() != null ? invalid.getMessage() : "Choose two readable photos.";
            } catch (IOException | RuntimeException | OutOfMemoryError failure) {
                error = saving ? "Could not save. Check free space and try another folder."
                    : "Could not build the stereo scene. Check free space and try two smaller local photos.";
            }
            String failure = error;
            runOnUiThread(() -> {
                if (isDestroyed() || isFinishing()) return;
                job = null;
                dialog.dismiss();
                complete(failure == null && !saving ? StereoProvider.uri(this) : null);
                if (failure != null) dialog = new AlertDialog.Builder(this).setTitle(saving ? "Save failed" : "Try another pair")
                    .setMessage(failure).setPositiveButton("OK", null).show();
                else if (saving) message("Stereo scene saved.");
            });
        });
    }

    @Override protected void onDestroy() {
        if (job != null) job.cancel(true);
        worker.shutdownNow();
        if (dialog != null) dialog.dismiss();
        complete(null);
        viewer.destroy();
        super.onDestroy();
    }
}
