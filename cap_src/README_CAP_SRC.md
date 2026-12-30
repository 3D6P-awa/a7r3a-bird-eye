# cap_src 说明

- `aed_sync9.c` / `aed_sync9.ko` / `meta_aed_sync9.S`：与启动地址无关的 hook 模块源码/构建产物。
- `build_module.py`、`mk_r9_tools.py`：Zig 0.13 构建脚本与现场生成器。
- **本包故意不包含** `r9_rearm.c/.ko`、`r9_read.c/.ko`：它们把某一次启动的 `aed_sync9` 静态地址烘焙进代码；每次相机启动/重新装 hook 后必须从当前 `busybox dmesg | busybox grep 'aed_sync9:'` 行重新运行 `mk_r9_tools.py <dmesg.txt>` 并编译，绝不能复用旧 boot 地址。
- `aed_sync9` 安装后不可 rmmod；vtable hook 留在 RAM，相机重启后清除。
