package org.maacourse.editorlab;

import android.app.UiAutomation;
import android.graphics.Rect;
import android.os.Bundle;
import android.os.SystemClock;
import android.text.TextUtils;
import android.view.accessibility.AccessibilityNodeInfo;

import java.util.ArrayList;
import java.util.List;

final class EditorInput {
    enum Result {
        OK, BAD_ARGUMENTS, WINDOW_NOT_READY, WRONG_APP, NO_FIELD,
        AMBIGUOUS_FIELD, UNSUPPORTED, EXISTING, REJECTED, NOT_VERIFIED
    }

    static Result fill(UiAutomation automation, String packageName, int x, int y, String text) {
        if (x < 0 || y < 0 || TextUtils.isEmpty(text)) {
            return Result.BAD_ARGUMENTS;
        }
        AccessibilityNodeInfo root = automation.getRootInActiveWindow();
        if (root == null || root.getPackageName() == null) {
            return Result.WINDOW_NOT_READY;
        }
        if (!TextUtils.equals(packageName, root.getPackageName())) {
            return Result.WRONG_APP;
        }
        List<AccessibilityNodeInfo> editors = new ArrayList<>();
        collectEditors(root, packageName, x, y, editors);
        if (editors.isEmpty()) {
            return Result.NO_FIELD;
        }
        if (editors.size() > 1) {
            return Result.AMBIGUOUS_FIELD;
        }
        AccessibilityNodeInfo field = editors.get(0);
        if ((field.getActions() & AccessibilityNodeInfo.ACTION_SET_TEXT) == 0) {
            return Result.UNSUPPORTED;
        }
        if (!field.isShowingHintText() && !TextUtils.isEmpty(field.getText())) {
            return TextUtils.equals(text, field.getText()) ? Result.OK : Result.EXISTING;
        }
        Bundle arguments = new Bundle();
        arguments.putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, text);
        if (!field.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, arguments)) {
            return Result.REJECTED;
        }
        for (int attempt = 0; attempt < 8; attempt++) {
            SystemClock.sleep(100);
            AccessibilityNodeInfo active = automation.getRootInActiveWindow();
            if (active == null || active.getWindowId() != field.getWindowId()
                    || !TextUtils.equals(packageName, active.getPackageName())) {
                return Result.NOT_VERIFIED;
            }
            if (field.refresh() && !field.isShowingHintText() && TextUtils.equals(text, field.getText())) {
                return Result.OK;
            }
        }
        return Result.NOT_VERIFIED;
    }

    private static void collectEditors(AccessibilityNodeInfo node, String packageName, int x, int y,
            List<AccessibilityNodeInfo> editors) {
        if (node == null || !TextUtils.equals(packageName, node.getPackageName())) {
            return;
        }
        if (node.isVisibleToUser() && node.isEnabled() && node.isEditable() && !node.isPassword()) {
            Rect bounds = new Rect();
            node.getBoundsInScreen(bounds);
            if (bounds.contains(x, y)) {
                editors.add(node);
            }
        }
        for (int i = 0; i < node.getChildCount(); i++) {
            collectEditors(node.getChild(i), packageName, x, y, editors);
        }
    }
}
