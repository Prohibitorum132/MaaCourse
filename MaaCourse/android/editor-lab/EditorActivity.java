package org.maacourse.editorlab;

import android.app.Activity;
import android.os.Build;
import android.os.Bundle;
import android.text.Editable;
import android.text.InputFilter;
import android.text.InputType;
import android.text.TextWatcher;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowInsets;
import android.view.WindowManager;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.TextView;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;

public final class EditorActivity extends Activity {
    EditText nativeEmpty;
    EditText nativeExisting;
    EditText nativeFiltered;
    WebView web;
    private EditText nativeNumber;
    volatile boolean webReady;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        LinearLayout content = new LinearLayout(this);
        content.setOrientation(LinearLayout.VERTICAL);
        content.setPadding(dp(16), dp(12), dp(16), 0);
        content.setFocusableInTouchMode(true);
        TextView title = new TextView(this);
        title.setText("MaaCourse Editor Lab");
        content.addView(title);
        nativeEmpty = addEditor(content, "Native empty");
        nativeExisting = addEditor(content, "Native existing");
        nativeExisting.setText("请输入答案");
        nativeFiltered = addEditor(content, "Native filter");
        nativeFiltered.setFilters(new InputFilter[]{new InputFilter.LengthFilter(2)});

        boolean imeProbe = getIntent().getBooleanExtra("ime_probe", false);
        if (imeProbe) {
            nativeNumber = addEditor(content, "Native number");
            nativeNumber.setInputType(InputType.TYPE_CLASS_NUMBER | InputType.TYPE_NUMBER_FLAG_SIGNED
                    | InputType.TYPE_NUMBER_FLAG_DECIMAL);
        }

        web = new WebView(this);
        web.getSettings().setJavaScriptEnabled(true);
        web.setWebViewClient(new WebViewClient() {
            @Override
            public void onPageFinished(WebView view, String url) {
                webReady = true;
            }
        });
        content.addView(web, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1));
        web.loadUrl("file:///android_asset/editors.html");
        setContentView(content);
        content.requestFocus();
        if (imeProbe) {
            web.post(this::recordImeState);
        }
        if (getIntent().getBooleanExtra("dispatch_probe", false)) {
            nativeEmpty.addOnLayoutChangeListener((view, left, top, right, bottom, oldLeft, oldTop, oldRight, oldBottom)
                    -> recordDispatchState());
            nativeEmpty.addTextChangedListener(new TextWatcher() {
                @Override
                public void beforeTextChanged(CharSequence text, int start, int count, int after) {}

                @Override
                public void onTextChanged(CharSequence text, int start, int before, int count) {}

                @Override
                public void afterTextChanged(Editable text) {
                    recordDispatchState();
                }
            });
        }
        if (getIntent().getBooleanExtra("inset", false)) {
            WindowManager.LayoutParams layout = getWindow().getAttributes();
            layout.gravity = Gravity.TOP | Gravity.RIGHT;
            layout.y = dp(54);
            layout.width = Math.round(getResources().getDisplayMetrics().widthPixels * 0.74f);
            layout.height = dp(390);
            getWindow().setAttributes(layout);
        }
    }

    private EditText addEditor(LinearLayout content, String hint) {
        EditText field = new EditText(this);
        field.setInputType(InputType.TYPE_CLASS_TEXT);
        field.setSingleLine(true);
        field.setHint(hint);
        content.addView(field, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(46)));
        return field;
    }

    private void recordDispatchState() {
        try {
            writeState("native-state", editorState(nativeEmpty));
        } catch (JSONException error) {
            throw new IllegalStateException("Could not record fixture editor", error);
        }
    }

    private void recordImeState() {
        if (isFinishing() || isDestroyed()) {
            return;
        }
        if (!webReady) {
            web.postDelayed(this::recordImeState, 150);
            return;
        }
        web.evaluateJavascript("window.imeProbeState()", value -> {
            try {
                JSONObject state = new JSONObject(value)
                        .put("native", editorState(nativeEmpty))
                        .put("existing", editorState(nativeExisting))
                        .put("filtered", editorState(nativeFiltered))
                        .put("number", editorState(nativeNumber))
                        .put("webHeight", web.getHeight());
                View decor = getWindow().getDecorView();
                WindowInsets insets = decor.getRootWindowInsets();
                if (Build.VERSION.SDK_INT >= 30 && insets != null) {
                    state.put("keyboard", insets.isVisible(WindowInsets.Type.ime()));
                }
                int[] location = new int[2];
                web.getLocationOnScreen(location);
                JSONObject fields = state.getJSONObject("web");
                for (java.util.Iterator<String> ids = fields.keys(); ids.hasNext();) {
                    JSONArray point = fields.getJSONObject(ids.next()).getJSONArray("point");
                    point.put(0, location[0] + point.getInt(0));
                    point.put(1, location[1] + point.getInt(1));
                }
                writeState("ime-state", state);
            } catch (JSONException error) {
                throw new IllegalStateException("Could not record fixture DOM", error);
            }
            web.postDelayed(this::recordImeState, 150);
        });
    }

    private static JSONObject editorState(EditText field) throws JSONException {
        int[] location = new int[2];
        field.getLocationOnScreen(location);
        return new JSONObject().put("focused", field.hasFocus()).put("text", field.getText().toString())
                .put("point", new JSONArray().put(location[0] + field.getWidth() / 2)
                        .put(location[1] + field.getHeight() / 2));
    }

    private void writeState(String name, JSONObject state) {
        Path snapshot = getFilesDir().toPath().resolve(name + ".json");
        Path staging = snapshot.resolveSibling(name + ".tmp");
        try {
            Files.write(staging, state.toString().getBytes(StandardCharsets.UTF_8));
            Files.move(staging, snapshot, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
        } catch (IOException error) {
            throw new IllegalStateException("Could not record fixture state", error);
        }
    }

    private int dp(int value) {
        return Math.round(value * getResources().getDisplayMetrics().density);
    }
}
