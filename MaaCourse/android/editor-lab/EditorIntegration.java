package org.maacourse.editorlab;

import android.accessibilityservice.AccessibilityServiceInfo;
import android.app.Activity;
import android.app.Instrumentation;
import android.app.UiAutomation;
import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.Point;
import android.graphics.Rect;
import android.os.Build;
import android.os.Bundle;
import android.os.SystemClock;
import android.view.InputDevice;
import android.view.MotionEvent;
import android.view.View;
import android.view.WindowInsets;
import android.view.WindowManager;
import android.view.accessibility.AccessibilityNodeInfo;
import android.view.accessibility.AccessibilityWindowInfo;
import android.view.inputmethod.EditorInfo;
import android.view.inputmethod.ExtractedText;
import android.view.inputmethod.ExtractedTextRequest;
import android.view.inputmethod.InputMethodManager;
import android.view.inputmethod.InputConnection;
import android.view.inputmethod.InputConnectionWrapper;

import org.json.JSONArray;

import java.lang.reflect.Method;
import java.nio.charset.StandardCharsets;
import java.util.Base64;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.TimeUnit;

public final class EditorIntegration extends Instrumentation {
    private static final String PACKAGE = "org.maacourse.editorlab";
    private static final String UNICODE = "中文，é e\u0301 🧪 𠮷";
    private final StringBuilder report = new StringBuilder();
    private UiAutomation automation;
    private EditorActivity editor;
    private int passed;

    @Override
    public void onCreate(Bundle arguments) {
        super.onCreate(arguments);
        start();
    }

    @Override
    public void onStart() {
        Bundle results = new Bundle();
        int code = Activity.RESULT_CANCELED;
        try {
            automation = getUiAutomation(UiAutomation.FLAG_DONT_SUPPRESS_ACCESSIBILITY_SERVICES);
            AccessibilityServiceInfo service = automation.getServiceInfo();
            service.flags |= AccessibilityServiceInfo.FLAG_RETRIEVE_INTERACTIVE_WINDOWS;
            automation.setServiceInfo(service);
            open(false);
            baselineFullScreen();
            keyboardLayout();
            open(true);
            baselineInset();
            nativeEditors();
            webEditors();
            changedWindowLayout();
            imeNativeEditors();
            code = Activity.RESULT_OK;
        } catch (Throwable failure) {
            report.append(android.util.Log.getStackTraceString(failure));
        } finally {
            if (editor != null) {
                runOnMainSync(editor::finish);
            }
            results.putString("stream", "\n" + report + "Passed cases: " + passed + "\n");
            finish(code, results);
        }
    }

    private void open(boolean inset) {
        if (editor != null) {
            runOnMainSync(editor::finish);
            waitForIdleSync();
        }
        Intent intent = new Intent(getTargetContext(), EditorActivity.class);
        intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
        intent.putExtra("inset", inset);
        editor = (EditorActivity) startActivitySync(intent);
        long deadline = SystemClock.uptimeMillis() + 6000;
        while (!editor.webReady && SystemClock.uptimeMillis() < deadline) {
            SystemClock.sleep(50);
        }
        expect(true, editor.webReady, "local page loaded");
        settle();
    }

    private void baselineFullScreen() throws Exception {
        Point empty = center(editor.nativeEmpty);
        describe("fullscreen native before focus", empty);
        expect("OK", legacy(empty, UNICODE), "legacy native");
        expect(UNICODE, nativeValue(editor.nativeEmpty), "legacy native actual value");

        Point existing = center(editor.nativeExisting);
        expect("OK", legacy(existing, "覆盖"), "legacy literal treated as hint");
        expect("覆盖", nativeValue(editor.nativeExisting), "legacy overwrites real value");
        passed++;
    }

    private void baselineInset() throws Exception {
        Point point = center(editor.nativeEmpty);
        Rect root = bounds(automation.getRootInActiveWindow());
        Bitmap screenshot = automation.takeScreenshot();
        Point legacyPoint = new Point(Math.round((float) point.x * root.right / screenshot.getWidth()),
                Math.round((float) point.y * root.bottom / screenshot.getHeight()));
        report.append("Screen ").append(screenshot.getWidth()).append("x").append(screenshot.getHeight())
                .append(", root ").append(root).append(", field ").append(point)
                .append(", legacy ").append(legacyPoint).append('\n');
        screenshot.recycle();
        expect(false, bounds(nodeAt(automation.getRootInActiveWindow(), point)).contains(legacyPoint.x, legacyPoint.y),
                "legacy point misses inset field");
        expect("NO_FIELD", legacy(point, UNICODE), "legacy inset result");
        expect("", nativeValue(editor.nativeEmpty), "legacy inset leaves field empty");
        passed++;
    }

    private void nativeEditors() {
        Point empty = center(editor.nativeEmpty);
        Point existing = center(editor.nativeExisting);
        expect(EditorInput.Result.WRONG_APP, EditorInput.fill(automation, PACKAGE + ".other", empty.x, empty.y, UNICODE),
                "wrong window");
        expect(EditorInput.Result.OK, fill(empty, UNICODE), "native without focus");
        expect(UNICODE, nativeValue(editor.nativeEmpty), "native exact value");
        expect(EditorInput.Result.OK, fill(empty, UNICODE), "same value");
        expect(EditorInput.Result.EXISTING, fill(existing, "覆盖"), "native real text");
        expect("请输入答案", nativeValue(editor.nativeExisting), "native original preserved");
        expect(EditorInput.Result.NOT_VERIFIED, fill(center(editor.nativeFiltered), "甲乙丙"), "filtered actual value");
        expect("甲乙", nativeValue(editor.nativeFiltered), "filtered value read independently");
        passed++;
    }

    private void keyboardLayout() {
        Point before = center(editor.nativeFiltered);
        describe("fullscreen native before requesting keyboard", before);
        describeKeyboard("fullscreen native before focus");
        tap(before);
        requestKeyboard(editor.nativeFiltered);
        boolean shown = describeKeyboard("fullscreen native");
        Point after = center(editor.nativeFiltered);
        describe("fullscreen native after requesting keyboard", after);
        if (shown) {
            expect(EditorInput.Result.OK, fill(after, "甲乙"), "native with keyboard");
            expect("甲乙", nativeValue(editor.nativeFiltered), "native with keyboard actual value");
        }
        runOnMainSync(() -> editor.getSystemService(InputMethodManager.class)
                .hideSoftInputFromWindow(editor.nativeFiltered.getWindowToken(), 0));
        settle();
        if (shown) {
            expect(false, describeKeyboard("fullscreen native after hiding"), "keyboard hidden");
            expect("甲乙", nativeValue(editor.nativeFiltered), "native value after keyboard hides");
            passed++;
        }
    }

    private void webEditors() throws Exception {
        Point single = webPoint("single");
        describe("Web input before focus", single);
        expect(EditorInput.Result.OK, fill(single, UNICODE), "Web input without focus");
        expect(UNICODE, dom("document.getElementById('single').value"), "Web input DOM readback");

        Point multi = webPoint("multi");
        describe("textarea before focus", multi);
        tap(multi);
        requestKeyboard(editor.web);
        expect("multi", dom("document.activeElement.id"), "textarea DOM focus");
        Point current = webPoint("multi");
        describeKeyboard("Web textarea");
        describe("textarea after gaining focus", current);
        expect(EditorInput.Result.OK, fill(current, UNICODE + "\n第二行"), "focused Web textarea");
        expect(UNICODE + "\n第二行", dom("document.getElementById('multi').value"), "multiline DOM readback");
        expect(UNICODE, dom("document.getElementById('single').value"), "other Web field preserved");
        expect(EditorInput.Result.EXISTING, fill(webPoint("existing"), "覆盖"), "Web field with existing value");
        expect("保留文字", dom("document.getElementById('existing').value"), "Web original preserved");
        passed++;
    }

    private void requestKeyboard(View field) {
        runOnMainSync(() -> {
            if (Build.VERSION.SDK_INT >= 30) {
                field.getWindowInsetsController().show(WindowInsets.Type.ime());
            } else {
                editor.getSystemService(InputMethodManager.class).showSoftInput(field, InputMethodManager.SHOW_IMPLICIT);
            }
        });
        settle();
    }

    private void changedWindowLayout() {
        open(true);
        Point before = center(editor.nativeEmpty);
        runOnMainSync(() -> {
            WindowManager.LayoutParams layout = editor.getWindow().getAttributes();
            layout.y += Math.round(120 * editor.getResources().getDisplayMetrics().density);
            editor.getWindow().setAttributes(layout);
        });
        settle();
        Point after = center(editor.nativeEmpty);
        report.append("Moved fixture field: ").append(before).append(" -> ").append(after).append('\n');
        expect(EditorInput.Result.NO_FIELD, fill(before, UNICODE), "obsolete screen coordinates");
        expect("", nativeValue(editor.nativeEmpty), "obsolete point left intended field empty");
        expect(EditorInput.Result.OK, fill(after, UNICODE), "fresh screen coordinates");
        expect(UNICODE, nativeValue(editor.nativeEmpty), "fresh point wrote exact value");
        passed++;
    }

    private void imeNativeEditors() {
        open(false);
        runOnMainSync(() -> {
            expect(EditorLabIme.Result.OK, EditorLabIme.writeSample(editor.nativeEmpty
                    .onCreateInputConnection(new EditorInfo())), "IME empty native editor");
            expect(EditorLabIme.SAMPLE, editor.nativeEmpty.getText().toString(), "IME exact native value");
            expect(EditorLabIme.Result.EXISTING, EditorLabIme.writeSample(editor.nativeExisting
                    .onCreateInputConnection(new EditorInfo())), "IME existing native editor");
            expect("请输入答案", editor.nativeExisting.getText().toString(), "IME original native value");
            expect(EditorLabIme.Result.NOT_VERIFIED, EditorLabIme.writeSample(editor.nativeFiltered
                    .onCreateInputConnection(new EditorInfo())), "IME filtered native editor");
            editor.nativeEmpty.setText("");
            InputConnection webStyleSnapshot = new InputConnectionWrapper(
                    editor.nativeEmpty.onCreateInputConnection(new EditorInfo()), false) {
                @Override
                public ExtractedText getExtractedText(ExtractedTextRequest request, int flags) {
                    ExtractedText snapshot = super.getExtractedText(request, flags);
                    snapshot.partialStartOffset = -1;
                    snapshot.partialEndOffset = 0;
                    return snapshot;
                }
            };
            expect(EditorLabIme.Result.OK, EditorLabIme.writeSample(webStyleSnapshot),
                    "IME full snapshot with zero partial end");

            EditorInfo richEditor = new EditorInfo();
            richEditor.packageName = "com.chaoxing.mobile";
            richEditor.inputType = 180385; // EditorInfo captured on the Chaoxing quiz page.
            boolean wrapped = EditorLabIme.hasChaoxingParagraphWrapper(richEditor);
            expect(true, wrapped, "Chaoxing rich editor preserves a paragraph terminator");
            expect(true, EditorLabIme.isEmptyEditor("\n", wrapped), "newline-only empty editor");
            expect(true, EditorLabIme.isEmptyEditor("\u200b\n", wrapped), "empty editor with zero-width placeholder");
            expect(false, EditorLabIme.isEmptyEditor("人工答案\n", wrapped), "existing answer is protected");
            expect(true, EditorLabIme.matchesText("中文，English 123！", "\u200b中文，English 123！\n", wrapped),
                    "exact answer with paragraph wrapper matches on retry");
            expect(false, EditorLabIme.matchesText("中文，English 123！", "中文，English 123？\n", wrapped),
                    "changed answer does not match");
            richEditor.packageName = "org.maacourse.editorlab";
            expect(false, EditorLabIme.isEmptyEditor("\n", EditorLabIme.hasChaoxingParagraphWrapper(richEditor)),
                    "ordinary editors retain an existing newline");
        });
        passed++;
    }

    private boolean describeKeyboard(String label) {
        boolean[] visible = new boolean[1];
        int[] geometry = new int[3];
        runOnMainSync(() -> {
            Rect frame = new Rect();
            View decor = editor.getWindow().getDecorView();
            decor.getWindowVisibleDisplayFrame(frame);
            geometry[0] = frame.bottom;
            geometry[1] = editor.web.getHeight();
            if (Build.VERSION.SDK_INT >= 30) {
                WindowInsets insets = decor.getRootWindowInsets();
                if (insets != null) {
                    visible[0] = insets.isVisible(WindowInsets.Type.ime());
                    geometry[2] = insets.getInsets(WindowInsets.Type.ime()).bottom;
                }
            }
        });
        if (Build.VERSION.SDK_INT < 30) {
            for (AccessibilityWindowInfo window : automation.getWindows()) {
                visible[0] |= window.getType() == AccessibilityWindowInfo.TYPE_INPUT_METHOD;
            }
        }
        report.append(label).append(" keyboard visible=").append(visible[0])
                .append(", IME bottom inset=").append(geometry[2]).append(", visible bottom=").append(geometry[0])
                .append(", WebView height=").append(geometry[1]).append('\n');
        return visible[0];
    }

    private String legacy(Point point, String value) throws Exception {
        Bitmap screenshot = automation.takeScreenshot();
        String[] args = {"fill", PACKAGE, String.valueOf(point.x / (double) screenshot.getWidth()),
                String.valueOf(point.y / (double) screenshot.getHeight()),
                Base64.getEncoder().encodeToString(value.getBytes(StandardCharsets.UTF_8))};
        screenshot.recycle();
        Method method = Class.forName("QuizInput").getDeclaredMethod("fill", Object.class, String.class, String[].class);
        method.setAccessible(true);
        return (String) method.invoke(null, automation.getRootInActiveWindow(), PACKAGE, args);
    }

    private EditorInput.Result fill(Point point, String text) {
        return EditorInput.fill(automation, PACKAGE, point.x, point.y, text);
    }

    private void describe(String label, Point point) {
        AccessibilityNodeInfo root = automation.getRootInActiveWindow();
        AccessibilityNodeInfo node = nodeAt(root, point);
        report.append(label).append(", root=").append(bounds(root)).append(", point=").append(point);
        if (node != null) {
            report.append(", bounds=").append(bounds(node)).append(", editable=").append(node.isEditable())
                    .append(", focused=").append(node.isFocused()).append(", hint=").append(node.isShowingHintText())
                    .append(", actions=").append(node.getActionList()).append(", windowId=").append(node.getWindowId());
        }
        report.append(", windows=");
        for (AccessibilityWindowInfo window : automation.getWindows()) {
            Rect rect = new Rect();
            window.getBoundsInScreen(rect);
            report.append(window.getType()).append('/').append(window.getId()).append('/').append(rect).append(' ');
        }
        report.append('\n');
    }

    private static AccessibilityNodeInfo nodeAt(AccessibilityNodeInfo node, Point point) {
        if (node == null) {
            return null;
        }
        if (node.isEditable() && bounds(node).contains(point.x, point.y)) {
            return node;
        }
        for (int i = 0; i < node.getChildCount(); i++) {
            AccessibilityNodeInfo child = nodeAt(node.getChild(i), point);
            if (child != null) {
                return child;
            }
        }
        return null;
    }

    private static Rect bounds(AccessibilityNodeInfo node) {
        Rect rect = new Rect();
        node.getBoundsInScreen(rect);
        return rect;
    }

    private Point center(View view) {
        Point result = new Point();
        runOnMainSync(() -> {
            int[] xy = new int[2];
            view.getLocationOnScreen(xy);
            result.set(xy[0] + view.getWidth() / 2, xy[1] + view.getHeight() / 2);
        });
        return result;
    }

    private String nativeValue(android.widget.EditText field) {
        String[] result = new String[1];
        runOnMainSync(() -> result[0] = field.getText().toString());
        return result[0];
    }

    private Point webPoint(String id) throws Exception {
        JSONArray values = new JSONArray(evaluate("(() => {const r=document.getElementById('" + id
                + "').getBoundingClientRect(); return [r.x+r.width/2,r.y+r.height/2,devicePixelRatio]})()"));
        int[] xy = new int[2];
        runOnMainSync(() -> editor.web.getLocationOnScreen(xy));
        double scale = values.getDouble(2);
        return new Point(xy[0] + (int) Math.round(values.getDouble(0) * scale),
                xy[1] + (int) Math.round(values.getDouble(1) * scale));
    }

    private String dom(String expression) throws Exception {
        return new JSONArray("[" + evaluate(expression) + "]").getString(0);
    }

    private String evaluate(String expression) throws InterruptedException {
        ArrayBlockingQueue<String> result = new ArrayBlockingQueue<>(1);
        runOnMainSync(() -> editor.web.evaluateJavascript(expression, result::add));
        String value = result.poll(5, TimeUnit.SECONDS);
        if (value == null) {
            throw new AssertionError("WebView JavaScript read timed out");
        }
        return value;
    }

    private void tap(Point point) {
        long now = SystemClock.uptimeMillis();
        for (int action : new int[]{MotionEvent.ACTION_DOWN, MotionEvent.ACTION_UP}) {
            MotionEvent event = MotionEvent.obtain(now, SystemClock.uptimeMillis(), action, point.x, point.y, 0);
            event.setSource(InputDevice.SOURCE_TOUCHSCREEN);
            expect(true, automation.injectInputEvent(event, true), "tap fixture field");
            event.recycle();
        }
    }

    private void settle() {
        waitForIdleSync();
        SystemClock.sleep(650);
    }

    private void expect(Object expected, Object actual, String label) {
        if (!expected.equals(actual)) {
            throw new AssertionError(label + " expected [" + expected + "] but got [" + actual + "]");
        }
        report.append(label).append(" = ").append(actual.toString().replace("\n", "\\n")).append('\n');
    }
}
