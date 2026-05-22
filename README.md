# 数据管理插件

合并人格管理与会话管理。

## 指令
- `/pers list`
- `/pers show <序号>`
- `/pers edit <序号> <新提示词>`
- `/conv list all`
- `/conv convlist <inner_id>`
- `/conv convshow <conv_id>`
- `/conv convout [conv_id]`
- `/conv convdel <conv_id>`：删除该轮及之后内容（不备份）

## LLM 工具
- `pers_list`
- `pers_get(index)`
- `pers_set(index, new_prompt)`
