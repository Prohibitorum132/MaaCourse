import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Base64;
import java.util.List;
import java.lang.reflect.Method;
import java.util.concurrent.TimeUnit;

public final class QuizInput {
    private static final int SET_TEXT = 0x00200000;
    private static final int CLICK = 0x10;
    private static final Class<?> NODE = androidClass("android.view.accessibility.AccessibilityNodeInfo");
    private static final Class<?> RECT = androidClass("android.graphics.Rect");
    private static final Class<?> BUNDLE = androidClass("android.os.Bundle");

    private static Class<?> androidClass(String name) {
        try {
            return Class.forName(name);
        } catch (ClassNotFoundException error) {
            throw new IllegalStateException(error);
        }
    }

    private static Object value(Object node, String name) throws Exception {
        return NODE.getMethod(name).invoke(node);
    }

    private static Object bounds(Object node) throws Exception {
        Object rect = RECT.getConstructor().newInstance();
        NODE.getMethod("getBoundsInScreen", RECT).invoke(node, rect);
        return rect;
    }

    private static boolean belongsTo(Object node, String pkg) throws Exception {
        return node != null && pkg.equals(String.valueOf(value(node, "getPackageName")));
    }

    private static Object activeRoot(Object automation) throws Exception {
        Method read = automation.getClass().getMethod("getRootInActiveWindow");
        for (int attempt = 0; attempt < 10; attempt++) {
            Object root = read.invoke(automation);
            if (root != null && value(root, "getPackageName") != null) {
                return root;
            }
            if (attempt < 9) {
                Thread.sleep(150);
            }
        }
        return null;
    }

    private static Object child(Object node, int index) throws Exception {
        return NODE.getMethod("getChild", int.class).invoke(node, index);
    }

    private static Object editableAt(Object node, String pkg, int x, int y, int depth) throws Exception {
        if (depth > 64 || !belongsTo(node, pkg) ||
                !(Boolean) RECT.getMethod("contains", int.class, int.class).invoke(bounds(node), x, y)) {
            return null;
        }
        if ((Boolean) value(node, "isEditable") && !(Boolean) value(node, "isPassword")
                && (Boolean) value(node, "isVisibleToUser") && ((Integer) value(node, "getActions") & SET_TEXT) != 0) {
            return node;
        }
        for (int i = 0, count = (Integer) value(node, "getChildCount"); i < count; i++) {
            Object found = editableAt(child(node, i), pkg, x, y, depth + 1);
            if (found != null) {
                return found;
            }
        }
        return null;
    }

    private static String fill(Object root, String pkg, String[] args) throws Exception {
        Object frame = bounds(root);
        int x = (int) Math.round(RECT.getField("right").getInt(frame) * Double.parseDouble(args[2]));
        int y = (int) Math.round(RECT.getField("bottom").getInt(frame) * Double.parseDouble(args[3]));
        Object field = editableAt(root, pkg, x, y, 0);
        if (field == null) {
            return "NO_FIELD";
        }
        return writeText(field, args[4], true);
    }

    private static void editorsAt(Object node, String pkg, int x, int y, List<Object> matches) throws Exception {
        if (!belongsTo(node, pkg) || matches.size() > 1) {
            return;
        }
        if ((Boolean) value(node, "isEditable") && (Boolean) value(node, "isEnabled")
                && !(Boolean) value(node, "isPassword") && (Boolean) value(node, "isVisibleToUser")
                && (Boolean) RECT.getMethod("contains", int.class, int.class).invoke(bounds(node), x, y)) {
            matches.add(node);
        }
        for (int i = 0, count = (Integer) value(node, "getChildCount"); i < count; i++) {
            editorsAt(child(node, i), pkg, x, y, matches);
        }
    }

    private static String fillScreen(Object automation, Object root, String pkg, String[] args) throws Exception {
        Object screenshot = automation.getClass().getMethod("takeScreenshot").invoke(automation);
        if (screenshot == null) {
            return "WINDOW_NOT_READY";
        }
        int x, y;
        try {
            Class<?> bitmap = screenshot.getClass();
            x = (int) Math.round((Integer) bitmap.getMethod("getWidth").invoke(screenshot)
                    * Double.parseDouble(args[2]));
            y = (int) Math.round((Integer) bitmap.getMethod("getHeight").invoke(screenshot)
                    * Double.parseDouble(args[3]));
        } finally {
            screenshot.getClass().getMethod("recycle").invoke(screenshot);
        }
        Object current = activeRoot(automation);
        if (current == null) {
            return "WINDOW_NOT_READY";
        }
        if (!belongsTo(current, pkg) || !value(root, "getWindowId").equals(value(current, "getWindowId"))) {
            return "WRONG_APP";
        }
        List<Object> matches = new ArrayList<>();
        editorsAt(current, pkg, x, y, matches);
        if (matches.isEmpty()) {
            return "NO_FIELD";
        }
        if (matches.size() != 1) {
            return "AMBIGUOUS_FIELD";
        }
        Object field = matches.get(0);
        if (!(Boolean) value(field, "refresh")) {
            return "NO_FIELD";
        }
        if (((Integer) value(field, "getActions") & SET_TEXT) == 0) {
            return "UNSUPPORTED";
        }
        return writeText(field, args[4], false);
    }

    private static String writeText(Object field, String encoded, boolean legacy) throws Exception {
        String text = new String(Base64.getDecoder().decode(encoded), StandardCharsets.UTF_8);
        CharSequence current = (CharSequence) value(field, "getText");
        boolean hint = (Boolean) value(field, "isShowingHintText");
        if (current != null && text.contentEquals(current) && (legacy || !hint)) {
            return "OK";
        }
        if (current != null && current.length() > 0 && !hint
                && !(legacy && "请输入答案".contentEquals(current))) {
            return "EXISTING";
        }
        Object data = BUNDLE.getConstructor().newInstance();
        BUNDLE.getMethod("putCharSequence", String.class, CharSequence.class)
                .invoke(data, "ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE", text);
        if (!(Boolean) NODE.getMethod("performAction", int.class, BUNDLE).invoke(field, SET_TEXT, data)) {
            return "REJECTED";
        }
        for (int attempt = 0; attempt < 8; attempt++) {
            Thread.sleep(100);
            if ((Boolean) value(field, "refresh") && text.equals(String.valueOf(value(field, "getText")))
                    && (legacy || !(Boolean) value(field, "isShowingHintText"))) {
                return "OK";
            }
        }
        return "NOT_VERIFIED";
    }

    private static boolean focusedEditor(Object node) throws Exception {
        return (Boolean) value(node, "isFocused") && (Boolean) value(node, "isEditable")
                && (Boolean) value(node, "isEnabled") && !(Boolean) value(node, "isPassword")
                && (Boolean) value(node, "isVisibleToUser");
    }

    private static Object findFocusedEditor(Object node, String pkg, int depth) throws Exception {
        if (depth > 64 || !belongsTo(node, pkg)) {
            return null;
        }
        if (focusedEditor(node)) {
            return node;
        }
        for (int i = 0, count = (Integer) value(node, "getChildCount"); i < count; i++) {
            Object found = findFocusedEditor(child(node, i), pkg, depth + 1);
            if (found != null) {
                return found;
            }
        }
        return null;
    }

    private static String focusedText(Object root, String pkg, String[] args) throws Exception {
        Object field = NODE.getMethod("findFocus", int.class).invoke(root, 1); // FOCUS_INPUT
        if (!belongsTo(field, pkg) || !focusedEditor(field)) {
            field = findFocusedEditor(root, pkg, 0);
        }
        if (field == null || !(Boolean) value(field, "refresh") || !focusedEditor(field)) {
            return "NO_EDITOR";
        }
        // UiAutomation assigns new window IDs when its last accessibility connection closes.
        String focus = value(root, "getSourceNodeId") + ":" + value(field, "getSourceNodeId");
        if ("text_focus".equals(args[0])) {
            return "OK " + focus;
        }
        if (!focus.equals(args[2])) {
            return "FOCUS_CHANGED";
        }
        CharSequence snapshot = (CharSequence) value(field, "getText");
        String current = snapshot == null || (Boolean) value(field, "isShowingHintText")
                ? "" : snapshot.toString();
        String expected = new String(Base64.getDecoder().decode(args[3]), StandardCharsets.UTF_8);
        if ("text_verify".equals(args[0]) || "text_verify_wrapped".equals(args[0])) {
            if ("text_verify_wrapped".equals(args[0]) && !expected.equals(current)) {
                current = stripParagraphWrapper(current);
            }
            return expected.equals(current) ? "OK" : "NOT_VERIFIED";
        }
        if (expected.isEmpty() || expected.indexOf('\0') >= 0 || expected.contains("%s")) {
            return "BAD_TEXT";
        }
        if (expected.equals(current)) {
            return "OK";
        }
        boolean wrapped = current.indexOf('\u200b') >= 0 && stripParagraphWrapper(current).isEmpty();
        if (!current.isEmpty() && !wrapped) {
            return "EXISTING";
        }

        // Pass the text as one argument to Android's input command, including quotes and whitespace.
        Process process = new ProcessBuilder("/system/bin/input", "text", expected)
                .redirectErrorStream(true).start();
        if (!process.waitFor(4, TimeUnit.SECONDS)) {
            process.destroyForcibly();
            return "NOT_VERIFIED";
        }
        if (process.exitValue() != 0) {
            return "REJECTED";
        }
        return wrapped ? "OK_WRAPPED" : "OK";
    }

    private static String stripParagraphWrapper(String text) {
        if (text.endsWith("\n")) {
            text = text.substring(0, text.length() - 1);
        }
        if (text.startsWith("\u200b")) {
            return text.substring(1);
        }
        return text.endsWith("\u200b") ? text.substring(0, text.length() - 1) : text;
    }

    private static final class Dialog {
        boolean prompt;
        boolean cancel;
        Object action;
        boolean ambiguous;
        boolean incomplete;
    }

    private static void inspectDialog(Object node, String pkg, Dialog dialog, int depth) throws Exception {
        if (depth > 64 || !belongsTo(node, pkg)) {
            return;
        }
        String label = String.valueOf(value(node, "getText")).replaceAll("\\s+", "");
        boolean clickable = (Boolean) value(node, "isClickable") && (Boolean) value(node, "isVisibleToUser");
        if (label.contains("题") && (label.contains("未答") || label.contains("未作答") || label.contains("未完成"))) {
            dialog.incomplete = true;
        }
        if ((label.contains("确认提交") || label.contains("确定提交") || label.contains("是否提交")
                || label.contains("提交后")) && !label.contains("未答") && !label.contains("未完成")) {
            dialog.prompt = true;
        }
        if (clickable && label.equals("取消")) {
            dialog.cancel = true;
        } else if (clickable && (label.equals("确定") || label.equals("确认")
                || label.equals("确认提交") || label.equals("确定提交"))) {
            dialog.ambiguous |= dialog.action != null;
            dialog.action = node;
        }
        for (int i = 0, count = (Integer) value(node, "getChildCount"); i < count; i++) {
            inspectDialog(child(node, i), pkg, dialog, depth + 1);
        }
    }

    private static String confirm(Object root, String pkg) throws Exception {
        Dialog dialog = new Dialog();
        inspectDialog(root, pkg, dialog, 0);
        if (!dialog.prompt || !dialog.cancel || dialog.action == null || dialog.ambiguous || dialog.incomplete) {
            return "NO_DIALOG";
        }
        return (Boolean) NODE.getMethod("performAction", int.class).invoke(dialog.action, CLICK)
                ? "OK" : "REJECTED";
    }

    public static void main(String[] args) {
        boolean filling = args.length == 5 && "fill".equals(args[0]);
        boolean fillingScreen = args.length == 5 && "fill_screen".equals(args[0]);
        boolean confirming = args.length == 2 && "confirm".equals(args[0]);
        boolean checkingEditor = args.length == 2 && "text_focus".equals(args[0]);
        boolean editingText = args.length == 4 && ("text_commit".equals(args[0])
                || "text_verify".equals(args[0]) || "text_verify_wrapped".equals(args[0]));
        Object automation = null;
        Thread worker = null;
        String result;
        try {
            androidClass("android.os.Looper").getMethod("prepareMainLooper").invoke(null);
            Class<?> handler = androidClass("android.os.HandlerThread");
            worker = (Thread) handler.getConstructor(String.class).newInstance("MaaCourseAccessibility");
            worker.start();
            Object looper = handler.getMethod("getLooper").invoke(worker);
            Class<?> type = androidClass("android.app.UiAutomation");
            Object connection = androidClass("android.app.UiAutomationConnection").getConstructor().newInstance();
            automation = type.getConstructor(androidClass("android.os.Looper"),
                    androidClass("android.app.IUiAutomationConnection")).newInstance(looper, connection);
            type.getMethod("connect", int.class).invoke(automation, 1);
            Object root = activeRoot(automation);
            if (root == null) {
                result = "WINDOW_NOT_READY";
            } else if (args.length < 2) {
                result = "BAD_ARGUMENTS";
            } else if (!belongsTo(root, args[1])) {
                result = checkingEditor || editingText ? "NO_EDITOR" : "WRONG_APP";
            } else if (checkingEditor || editingText) {
                result = focusedText(root, args[1], args);
            } else if (filling) {
                result = fill(root, args[1], args);
            } else if (fillingScreen) {
                result = fillScreen(automation, root, args[1], args);
            } else if (confirming) {
                result = confirm(root, args[1]);
            } else {
                result = "BAD_ARGUMENTS";
            }
        } catch (Exception error) {
            Throwable cause = error.getCause() == null ? error : error.getCause();
            result = "ERROR_" + cause.getClass().getSimpleName();
        } finally {
            if (automation != null) {
                try {
                    automation.getClass().getMethod("disconnect").invoke(automation);
                } catch (Exception ignored) {
                }
            }
            if (worker != null) {
                try {
                    worker.getClass().getMethod("quitSafely").invoke(worker);
                } catch (Exception ignored) {
                }
            }
        }
        System.out.println(result);
        System.exit(0);
    }
}
