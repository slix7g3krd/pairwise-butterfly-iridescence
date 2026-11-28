# pairwise-butterfly-iridescence

## 领域

游戏、图形与多媒体

## 主题

蝴蝶翅膀的鳞片结构色

## 说明

鳞片局部坐标系、膜厚沿翅面插值、变形法线同步。

初始状态下 `graphics/butterfly.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
