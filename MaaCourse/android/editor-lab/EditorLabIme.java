package org.maacourse.editorlab;

import android.Manifest;
import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.inputmethodservice.InputMethodService;
import android.os.Build;
import android.text.InputType;
import android.text.TextUtils;
import android.util.Base64;
import android.view.View;
import android.view.inputmethod.EditorInfo;
import android.view.inputmethod.ExtractedText;
import android.view.inputmethod.ExtractedTextRequest;
import android.view.inputmethod.InputConnection;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.TextView;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.nio.charset.StandardCharsets;
import java.util.UUID;

public final class EditorLabIme extends InputMethodService {
    static final String SAMPLE = "中文，é e\u0301 🧪 𠮷";
    private static final String DIAGNOSTIC_SAMPLE = "输入法测试";
    private InputConnection diagnosticInput;
    private String diagnosticExpected;
    private int diagnosticStart;
    private String focusToken;
    private String pendingText;
    private boolean paragraphWrapper;
    private final BroadcastReceiver diagnostic = new BroadcastReceiver() {
        @Override
        public void onReceive(Context context, Intent intent) {
            try {
                setResultData(inspect(intent).toString());
                setResultCode(-1);
            } catch (JSONException error) {
                setResultData("ERROR_JSON");
                setResultCode(0);
            }
        }
    };

    enum Result {
        OK, NO_EDITOR, UNREADABLE, EXISTING, REJECTED, NOT_VERIFIED
    }

    @Override
    public void onCreate() {
        super.onCreate();
        IntentFilter filter = new IntentFilter("org.maacourse.editorlab.IME_DIAGNOSTIC");
        if (Build.VERSION.SDK_INT >= 33) {
            registerReceiver(diagnostic, filter, Manifest.permission.DUMP, null, Context.RECEIVER_EXPORTED);
        } else {
            registerReceiver(diagnostic, filter, Manifest.permission.DUMP, null);
        }
    }

    @Override
    public void onDestroy() {
        unregisterReceiver(diagnostic);
        super.onDestroy();
    }

    @Override
    public void onStartInput(EditorInfo editor, boolean restarting) {
        super.onStartInput(editor, restarting);
        diagnosticInput = null;
        focusToken = UUID.randomUUID().toString();
        pendingText = null;
    }

    @Override
    public void onFinishInput() {
        focusToken = null;
        pendingText = null;
        super.onFinishInput();
    }

    private JSONObject inspect(Intent request) throws JSONException {
        EditorInfo editor = getCurrentInputEditorInfo();
        InputConnection input = getCurrentInputConnection();
        String operation = request.getStringExtra("operation");
        if ("focus".equals(operation) || "commit".equals(operation) || "verify".equals(operation)
                || "verify_wrapped".equals(operation) || "hide".equals(operation)) {
            return textOperation(request, operation, editor, input);
        }
        JSONObject report = new JSONObject();
        report.put("package", editor == null ? "" : editor.packageName);
        report.put("inputType", editor == null ? 0 : editor.inputType);
        report.put("connection", input != null);
        String expected = request.getStringExtra("package");
        if (editor == null || editor.inputType == 0 || isPasswordInput(editor) || input == null
                || TextUtils.isEmpty(expected) || !expected.equals(editor.packageName)) {
            return report.put("status", Result.NO_EDITOR);
        }
        ExtractedText snapshot = input.getExtractedText(new ExtractedTextRequest(), 0);
        if (snapshot != null) {
            report.put("snapshotLength", snapshot.text == null ? -1 : snapshot.text.length());
            report.put("startOffset", snapshot.startOffset);
            report.put("partialStartOffset", snapshot.partialStartOffset);
            report.put("partialEndOffset", snapshot.partialEndOffset);
            report.put("selectionStart", snapshot.selectionStart);
            report.put("selectionEnd", snapshot.selectionEnd);
            report.put("emptyParagraph", isBlankParagraph(snapshot.text));
            if (snapshot.text != null && snapshot.text.length() <= 8) {
                JSONArray characters = new JSONArray();
                for (int i = 0; i < snapshot.text.length(); i++) {
                    characters.put((int) snapshot.text.charAt(i));
                }
                report.put("shortTextCharacters", characters);
            }
        }
        CharSequence previous = fullText(input);
        Result result;
        if ("inspect".equals(operation)) {
            result = previous == null ? Result.UNREADABLE : Result.OK;
        } else if ("sample".equals(operation)) {
            if (previous == null) {
                result = Result.UNREADABLE;
            } else if (isBlankParagraph(previous)
                    && snapshot != null && snapshot.selectionStart == snapshot.selectionEnd
                    && snapshot.selectionStart >= 0 && snapshot.selectionStart <= previous.length()) {
                diagnosticInput = input;
                String original = previous.toString();
                diagnosticStart = snapshot.selectionStart;
                diagnosticExpected = original.substring(0, diagnosticStart) + DIAGNOSTIC_SAMPLE
                        + original.substring(diagnosticStart);
                if (!input.commitText(DIAGNOSTIC_SAMPLE, 1)) {
                    result = Result.REJECTED;
                } else {
                    CharSequence written = fullText(input);
                    if (isDiagnosticSample(written)) {
                        diagnosticExpected = written.toString();
                        diagnosticStart = diagnosticExpected.indexOf(DIAGNOSTIC_SAMPLE);
                    }
                    result = TextUtils.equals(diagnosticExpected, written) ? Result.OK : Result.NOT_VERIFIED;
                }
            } else {
                result = Result.EXISTING;
            }
        } else if ("restore".equals(operation)) {
            if (input != diagnosticInput || !TextUtils.equals(diagnosticExpected, previous)) {
                result = Result.EXISTING;
            } else if (!input.setSelection(diagnosticStart, diagnosticStart + DIAGNOSTIC_SAMPLE.length())
                    || !input.commitText("", 1)) {
                result = Result.REJECTED;
            } else {
                CharSequence restored = fullText(input);
                result = isBlankParagraph(restored) ? Result.OK : Result.NOT_VERIFIED;
                if (result == Result.OK) {
                    diagnosticInput = null;
                }
            }
        } else if ("remove_sample".equals(operation)) {
            if (!isDiagnosticSample(previous)) {
                result = Result.EXISTING;
            } else if (!input.setSelection(previous.toString().indexOf(DIAGNOSTIC_SAMPLE),
                    previous.toString().indexOf(DIAGNOSTIC_SAMPLE) + DIAGNOSTIC_SAMPLE.length())
                    || !input.commitText("", 1)) {
                result = Result.REJECTED;
            } else {
                CharSequence restored = fullText(input);
                result = isBlankParagraph(restored) ? Result.OK : Result.NOT_VERIFIED;
            }
        } else {
            return report.put("status", "BAD_OPERATION");
        }
        CharSequence current = fullText(input);
        report.put("length", current == null ? -1 : current.length());
        report.put("exactSample", TextUtils.equals(DIAGNOSTIC_SAMPLE, current));
        report.put("sampleMatches", input == diagnosticInput && isDiagnosticSample(current));
        return report.put("status", result);
    }

    private JSONObject textOperation(Intent request, String operation, EditorInfo editor, InputConnection input)
            throws JSONException {
        JSONObject report = new JSONObject().put("protocol", 2);
        if (focusToken == null || editor == null || editor.inputType == 0 || isPasswordInput(editor)
                || input == null || !TextUtils.equals(editor.packageName, request.getStringExtra("package"))) {
            return report.put("status", Result.NO_EDITOR);
        }
        if ("focus".equals(operation)) {
            return report.put("status", Result.OK).put("focus", focusToken);
        }
        if (!focusToken.equals(request.getStringExtra("focus"))) {
            return report.put("status", "FOCUS_CHANGED");
        }
        if ("hide".equals(operation)) {
            requestHideSelf(0);
            return report.put("status", Result.OK);
        }
        CharSequence current = fullText(input);
        if (current == null) {
            return report.put("status", Result.UNREADABLE);
        }
        String encoded = request.getStringExtra("text");
        if (TextUtils.isEmpty(encoded)) {
            return report.put("status", "BAD_TEXT");
        }
        String text;
        try {
            text = new String(Base64.decode(encoded, Base64.NO_WRAP), StandardCharsets.UTF_8);
        } catch (IllegalArgumentException error) {
            return report.put("status", "BAD_TEXT");
        }
        if (text.isEmpty()) {
            return report.put("status", "BAD_TEXT");
        }
        boolean webParagraph = hasChaoxingParagraphWrapper(editor);
        boolean wrapped = webParagraph || (TextUtils.equals(text, pendingText) && paragraphWrapper);
        if ("verify".equals(operation) || "verify_wrapped".equals(operation)) {
            boolean allowWrapped = "verify_wrapped".equals(operation) || wrapped;
            boolean matches = (pendingText == null || TextUtils.equals(text, pendingText))
                    && matchesText(text, current, allowWrapped);
            return report.put("status", matches ? Result.OK : Result.NOT_VERIFIED);
        }
        if (!matchesText(text, current, wrapped)) {
            if (!isEmptyEditor(current, webParagraph)) {
                return report.put("status", Result.EXISTING);
            }
            wrapped = webParagraph || current.length() != 0;
            if (!input.commitText(text, 1)) {
                return report.put("status", Result.REJECTED);
            }
        }
        pendingText = text;
        paragraphWrapper = wrapped;
        return report.put("status", Result.OK);
    }

    static boolean isPasswordInput(EditorInfo editor) {
        int cls = editor.inputType & InputType.TYPE_MASK_CLASS;
        int variation = editor.inputType & InputType.TYPE_MASK_VARIATION;
        if (cls == InputType.TYPE_CLASS_TEXT) {
            return variation == InputType.TYPE_TEXT_VARIATION_PASSWORD
                    || variation == InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD
                    || variation == InputType.TYPE_TEXT_VARIATION_WEB_PASSWORD;
        }
        return cls == InputType.TYPE_CLASS_NUMBER
                && variation == InputType.TYPE_NUMBER_VARIATION_PASSWORD;
    }

    static boolean hasChaoxingParagraphWrapper(EditorInfo editor) {
        int mask = InputType.TYPE_MASK_CLASS | InputType.TYPE_MASK_VARIATION | InputType.TYPE_TEXT_FLAG_MULTI_LINE;
        int webEditor = InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_WEB_EDIT_TEXT
                | InputType.TYPE_TEXT_FLAG_MULTI_LINE;
        return "com.chaoxing.mobile".equals(editor.packageName) && (editor.inputType & mask) == webEditor;
    }

    static boolean isEmptyEditor(CharSequence text, boolean webParagraph) {
        return text.length() == 0
                || (isBlankParagraph(text) && (webParagraph || text.toString().contains("\u200b")));
    }

    static boolean matchesText(String expected, CharSequence current, boolean wrapped) {
        if (TextUtils.equals(expected, current)) {
            return true;
        }
        if (!wrapped) {
            return false;
        }
        // Ignore only the outer placeholder and paragraph terminator of a known rich-text field.
        String text = current.toString();
        if (text.endsWith("\n")) {
            text = text.substring(0, text.length() - 1);
        }
        if (text.startsWith("\u200b")) {
            text = text.substring(1);
        } else if (text.endsWith("\u200b")) {
            text = text.substring(0, text.length() - 1);
        }
        return expected.equals(text);
    }

    private static boolean isBlankParagraph(CharSequence text) {
        // The tested rich-text editor uses a zero-width space and a paragraph terminator in an empty field.
        return text != null && text.toString().replace("\n", "").replace("\u200b", "").isEmpty();
    }

    private static boolean isDiagnosticSample(CharSequence text) {
        return text != null && DIAGNOSTIC_SAMPLE.equals(text.toString().replace("\u200b", "").trim());
    }

    @Override
    public View onCreateInputView() {
        LinearLayout panel = new LinearLayout(this);
        panel.setOrientation(LinearLayout.VERTICAL);
        TextView status = new TextView(this);
        status.setText("在 Editor Lab 中选择一个空输入框");
        Button insert = new Button(this);
        insert.setText("输入测试文本");
        insert.setOnClickListener(view -> {
            EditorInfo editor = getCurrentInputEditorInfo();
            InputConnection input = editor != null && getPackageName().equals(editor.packageName)
                    ? getCurrentInputConnection() : null;
            status.setText(writeSample(input).name());
        });
        panel.addView(insert);
        panel.addView(status);
        return panel;
    }

    static Result writeSample(InputConnection input) {
        if (input == null) {
            return Result.NO_EDITOR;
        }
        CharSequence previous = fullText(input);
        if (previous == null) {
            return Result.UNREADABLE;
        }
        if (previous.length() > 0) {
            return TextUtils.equals(SAMPLE, previous) ? Result.OK : Result.EXISTING;
        }
        if (!input.commitText(SAMPLE, 1)) {
            return Result.REJECTED;
        }
        return TextUtils.equals(SAMPLE, fullText(input)) ? Result.OK : Result.NOT_VERIFIED;
    }

    private static CharSequence fullText(InputConnection input) {
        ExtractedText snapshot = input.getExtractedText(new ExtractedTextRequest(), 0);
        return snapshot != null && snapshot.startOffset == 0
                && snapshot.partialStartOffset == -1 ? snapshot.text : null;
    }
}
