# Android 文本输入测试

Editor Lab 包含原生 EditText、本地 WebView 的 input 和 textarea，以及带初始内容和长度限制的编辑器。测试 APK 使用独立包名 `org.maacourse.editorlab`。无障碍操作和输入回读都在测试应用中进行。现有 `quiz-input.dex` 用于调度和传输基线。

从 `MaaCourse` 目录运行。需要 JDK 17 或更高版本、Android SDK Platform 35、Build-Tools 35.0.0、项目的 Python 依赖，以及已连接的独立测试设备。将下面的 ADB 路径和设备序列号换成实际值。

```powershell
$adb = 'C:\Android\Sdk\platform-tools\adb.exe'
$serial = 'emulator-5554'
$apk = .\android\editor-lab\build.ps1 -Sdk $env:ANDROID_HOME | Select-Object -Last 1
& $adb -s $serial install -r $apk
& $adb -s $serial shell am instrument -w org.maacourse.editorlab/.EditorIntegration
$env:PYTHONPATH = '.'
python -B android/editor-lab/dispatch_check.py --adb $adb --serial $serial
python -B android/editor-lab/dispatch_check.py --adb $adb --serial $serial --screen-coordinates
python -B android/editor-lab/ime_check.py --adb $adb --serial $serial
python -B android/editor-lab/ime_check.py --adb $adb --serial $serial --backend ime
python -B android/editor-lab/ime_check.py --adb $adb --serial $serial --backend ime --quiz-flow
```

Instrumentation 对照实际屏幕像素和活动窗口边界，记录输入焦点、节点动作、键盘可见状态和布局尺寸，并分别从 EditText 或网页 DOM 读取最终值。测试还会移动编辑器窗口，检查旧坐标和刷新后的坐标。软键盘用例需要设备允许显示软件键盘。使用物理键盘或模拟器键盘映射时，可以在测试设备的设置中开启「显示屏幕键盘」。日志中的 `keyboard visible=true` 和 `Passed cases: 7` 表示软键盘用例已覆盖。

调度测试使用 MaaFramework 启动 DEX，先验证暂停后停止时编辑器仍为空，再验证暂停后恢复能够写入并回读完整的 Unicode 文本。带 `--screen-coordinates` 的用例使用 `quiz-input-screen.dex`，并把编辑器放在偏移窗口中。

如需重建 `quiz-input-screen.dex`，使用 `javac --release 8 -encoding UTF-8` 将 `android/QuizInput.java` 编译到空目录，再使用 D8 的 `--release --min-api 29` 将生成的全部类编译为 `classes.dex`，将其复制为 `android/quiz-input-screen.dex`。原 `quiz-input.dex` 保留为基线和确认弹窗组件。

手动验证输入法时，在测试设备的 Android 设置中启用并选择「Editor Lab 测试输入法」，打开 Editor Lab，点一个空输入框，再点键盘上的「输入测试文本」。键盘使用 Android 的公开输入接口，显示提交和完整回读结果。键盘按钮仅在 Editor Lab 的输入框生效。测试结束后可在 Android 设置换回平时使用的键盘。

ADB 诊断通过动态广播 `org.maacourse.editorlab.IME_DIAGNOSTIC` 运行，发送方需要 Android 的 `DUMP` 权限。请求必须用 `package` 指定当前编辑器所属应用，`operation` 支持 `inspect`、`sample`、`restore` 和 `remove_sample`。输入法须已启用并选中，目标输入框须已取得焦点。`sample` 仅向空框插入固定文本「输入法测试」，`restore` 核对同一输入连接和完整样本后移除样本文字。`remove_sample` 可在连接重建后移除完整匹配的固定样本。回读会识别本次实测富文本编辑器的零宽占位字符和段落换行，返回选区、字符长度及样本匹配状态。

2026 年 11 月 27 日，在 MuMu Android 15 的学习通章节 2.1 中，第 8 题两个空框均建立了输入连接，并通过固定中文样本的写入、延迟回读和清理。混合 Emoji、组合字符的样本在延迟回读时出现文本变化，完整 Unicode 兼容性仍待解决。测试后恢复了搜狗输入法和原键盘显示设置。自动模式现在使用同一个 IME 写入填空题。请在模拟器安装由本目录源码构建的 APK。程序确认文本焦点后写入，并在同一焦点上进行两次完整回读。随后收起键盘，恢复之前的输入法。
