本项目使用仅学习探讨，出现封号情况概不负责。


# MaaCourse 学习通课程助手

MaaCourse 通过 MaaFramework 连接 Android 模拟器，在 Windows 工作台管理课程队列、扫描章节任务点、查看学习记录，并提供本地题库和可视化流程编辑器。

## 快速开始

准备 Windows x64、Python 3.11 和已登录学习通的 Android 模拟器。在仓库根目录打开 PowerShell，首次运行时创建虚拟环境并安装依赖。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\MaaCourse\requirements.txt
.\MaaCourse\MaaCourse.cmd
```

在工作台点击「连接模拟器」，选择设备。以后可直接双击 `MaaCourse\MaaCourse.cmd` 启动。

## 项目导航

| 目录 | 内容 |
| --- | --- |
| [使用说明](MaaCourse/README.md) | 课程配置、题库、流程工作室和命令行示例 |
| [maacourse](MaaCourse/maacourse/) | 设备控制、页面识别、章节扫描和题库匹配 |
| [src](MaaCourse/src/) | 桌面界面、设置、调度与服务接口 |
| [tests](MaaCourse/tests/) | 单元测试、截图与 UI 节点样本 |

从仓库根目录运行回归测试。

```powershell
Push-Location .\MaaCourse
try { ..\.venv\Scripts\python.exe -B -m unittest discover -s tests -v }
finally { Pop-Location }
```

默认配置随源码保存在 `MaaCourse/config/`。本机设置、凭据、题库和诊断截图保存在 Git 忽略的 `MaaCourse/.maacourse/`。

## 框架与许可

本项目使用 [MaaFramework](https://github.com/MaaXYZ/MaaFramework) 5.16.1，安装依赖时由 `maafw` 提供运行库。框架许可见 [LGPL-3.0](LICENSE.md)。
