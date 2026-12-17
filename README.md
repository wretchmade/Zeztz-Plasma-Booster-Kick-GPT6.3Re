# Zeztz 等离子增幅骑士踢 · GPT-6.3 建模与特效测试

以《假面骑士 Zeztz》第 15 话的等离子增幅骑士踢为题，测试 GPT-6.3 在 Blender 中进行角色建模、骨骼绑定、场景搭建和特效制作的能力。画面通过三维渲染完成，未使用视频生成模型。

这里提供可编辑的精简工程。保留目录结构，用 Blender 5.2.1 LTS 打开 `.blend` 即可。预览和摆姿无需联网或启用脚本自动执行。

| [特效](01_Effects) | [人物建模](02_Characters/animation) | [场景建模](03_Sets) |
| --- | --- | --- |
| ![放射](preview/Spectrum.webp) | <img src="preview/Plasma-Booster-Front.webp" height="180" alt="等离子增幅"> | ![西侧洞口俯拍](preview/04-West-Portal-Aerial.webp) |
| 5 个体积样本、6 套电弧、两组刻印和路面破坏 | 闪电等离子、等离子增幅、暗影梦魇。各带一份引用模型的转台 | 六处独立布景，每处有地面和 45° 俯拍两个场景 |

## 直接修改

- **角色**　在 animation 内选中 POSE 骨架，动作编辑器中选 05 Weight transfer，播放 1–96 帧。Master 上切 IK/FK，移动 Hand_IK、Foot_IK 和对应 Pole。保持姿势切换可在文本编辑器手动运行 PlasmaControls.py。转台引用同级 animation。
- **场景**　在右上场景选择器切换 Street 和 Aerial 45°。四处室内布景的鸟瞰移开了遮挡上方的顶板。场景共享几何，编辑前可另存副本。
- **特效**　体积工程带一帧轻量 OpenVDB，保持 samples 相对位置。电弧文件可预演节选，保留几何节点和完整轨迹数据。示例图使用完整密度。原剧画面、音轨、参考照片和整片缓存均未包含。

## 按需展开

从仓库根目录执行，blender 指向本机 Blender 可执行文件。可按需只选一项。生成目录已从 Git 排除。

```sh
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P 03_Sets/grow.py -- plant portal
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P 01_Effects/Arcs/unroll.py -- charge dash ascent omen impact seven
```

植被输出到 03_Sets/grown，电弧输出到 01_Effects/Arcs/expanded。已有同名文件时先另存。重建体积需使用带 openvdb 和 NumPy 的 Blender 自带 Python，另装 SciPy。Windows 示例使用 PowerShell，按实际安装目录修改。

```powershell
$py = "C:\Program Files\Blender Foundation\Blender 5.2\5.2\python\bin\python.exe"
& $py -m pip install --no-deps --target ./01_Effects/Volumes/lib scipy==1.18.1
& $py ./01_Effects/Volumes/rebuild.py impact 18-24 --step 2
blender -b --factory-startup --disable-autoexec --python-exit-code 1 -P 01_Effects/Volumes/sequence.py -- impact 18-24 2
```

生成的动画在 01_Effects/Volumes/generated/x2。两条命令的步长需一致，1 对应拍摄精度。48 fps 体积帧范围为 ignition 27–506、charge 215–434、ascent 75–122、impact 3–100、seven 1–426。建议先按帧段生成，避免整段缓存占用大量空间。

## 使用范围

[MIT 许可](LICENSE-CODE.txt)限本项目原创 Python 代码。模型、角色造型、名称、标识、贴图、数据及预览图不在该代码许可内。本项目不代表官方，未附第三方素材的再分发授权。
