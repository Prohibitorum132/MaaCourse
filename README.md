# MaaCourse 学习通课程助手

MaaCourse 通过 MaaFramework 连接 Android 模拟器，在 Windows 工作台管理课程队列、扫描章节任务点、查看学习记录，并提供本地题库和可视化流程编辑器。

> [!WARNING]
> **本项目仅供学习、研究与技术交流。** 请遵守学校的学术诚信要求、课程规定及学习通平台的使用规则，切勿用于代学、代考或其他违规行为。
>
> 使用自动化工具可能导致账号受限或封禁、学习记录异常、成绩受影响等后果。请自行评估并承担使用风险。在法律允许的范围内，项目作者及贡献者对上述后果概不负责。

[快速开始](#快速开始) · [注意事项](#注意事项) · [项目结构](#项目结构) · [运行测试](#运行测试) · [详细使用说明](MaaCourse/README.md)

## 快速开始

准备 Windows x64、Python 3.11 和已登录学习通的 Android 模拟器。在仓库根目录打开 PowerShell，首次运行时创建虚拟环境并安装依赖。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\MaaCourse\requirements.txt
.\MaaCourse\MaaCourse.cmd
```

在工作台点击「连接模拟器」，选择设备。以后可直接双击 `MaaCourse\MaaCourse.cmd` 启动。

## 注意事项

- **先核对设备和课程。** 连接多个模拟器时，请确认设备地址、登录账号和所选课程。首次使用可先同步章节进度，核对识别结果。
- **留意页面变化。** 学习通更新、弹窗或界面布局变化都可能导致误识别。发现操作异常时，请点击「停止」，回到学习通核对实际进度。
- **谨慎提交测验。** 题库和 AI 生成的答案可能有误。默认由用户手动提交。若启用「整卷核实后自动提交」，程序会在核实填写情况后交卷，核实过程无法保证答案正确。
- **保护个人信息。** 启用 AI 或外部题库后，程序可能向配置的第三方服务发送题目截图、题干或选项。请先确认服务可信，反馈问题时请隐去姓名、学号、账号和 API 密钥。

## 项目结构

```text
MaaCourse/
├── MaaCourse.cmd       Windows 启动脚本
├── main.py             图形界面与命令行入口
├── requirements.txt    Python 依赖
├── maacourse/          设备控制、页面识别、章节扫描与题库匹配
├── src/
│   ├── gui/            桌面工作台与流程编辑器
│   ├── core/           课程管理、设置与任务调度
│   └── services/       MaaFramework 与 AI 服务接口
├── config/             默认配置与课程样例
├── resource/           识别模板、OCR 模型与流程资源
├── android/            Android 输入组件与 Editor Lab 测试应用
└── tests/              回归测试、截图与 UI 节点样本
```

运行后生成的 `MaaCourse/.maacourse/` 保存本机设置、凭据、题库、学习记录与诊断截图。Git 已忽略该目录，请勿将它打包上传到公开仓库或 Issue。

## 运行测试

在仓库根目录打开 PowerShell，运行以下命令。

```powershell
Push-Location .\MaaCourse
try { ..\.venv\Scripts\python.exe -B -m unittest discover -s tests -v }
finally { Pop-Location }
```
## 运行测试
本项目结构主要使用GPT进行辅助开发，代码可能比较史山，大部分功能都还没测试完成，如有问题可以发Issues描述一下问题，看情况修复。

## 框架与许可

本项目使用 [MaaFramework](https://github.com/MaaXYZ/MaaFramework) 5.16.1，安装依赖时由 `maafw` 提供运行库。框架许可见 [LGPL-3.0](LICENSE.md)。
